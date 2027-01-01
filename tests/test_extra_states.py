"""Fixed anchors for optional sortie/rank screens and non-action stop screens."""
from __future__ import annotations

import json
import math
from pathlib import Path
import shutil

import cv2
import numpy as np
import pytest

from gget_runner.vision import ScreenDetector


ROOT = Path(__file__).resolve().parents[1]
PROFILE_DIR = ROOT / "assets/profiles/default"
REFERENCE_DIR = ROOT / "tests/fixtures/references"
STATES = ("sortie_terrain", "rank_up", "update_required", "reward_blocked", "date_changed", "other_login", "network_retry", "loading")
TAPS = {"sortie_terrain": (.598, .787), "rank_up": (.5, .9), "network_retry": (.598, .787)}
SIZES = ((640, 360), (960, 540), (1280, 720), (1920, 1080))
PROFILE = json.loads((PROFILE_DIR / "profile.json").read_text(encoding="utf-8-sig"))
COMPACT_LAYOUT = {
    "date_changed": {"header": (580, 142), "body": (555, 317), "button": (579, 546)},
    "other_login": {"header": (580, 142), "body": (534, 317), "button": (585, 546)},
    "network_retry": {"header": (580, 142), "code": (556, 300), "body": (468, 367), "button": (714, 545), "back": (460, 546)},
    "loading": {"header": (1107, 670), "spinner": (1062, 666)},
}


def load_frame(name):
    if name in COMPACT_LAYOUT:
        # Keep older diagnostics private/local. A minimal dialog assembled from
        # the compact production text crops supports negative guard regressions.
        frame = np.zeros((720, 1280, 3), np.uint8)
        frame[125:595, 290:990] = (196, 194, 203)
        for anchor in state_profile(name)["templates"]:
            patch = cv2.imdecode(np.frombuffer((PROFILE_DIR / anchor["path"]).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            x, y = COMPACT_LAYOUT[name][anchor["name"]]
            height, width = patch.shape[:2]
            frame[y:y + height, x:x + width] = patch
        return frame
    frame = cv2.imdecode(np.frombuffer((REFERENCE_DIR / f"{name}.png").read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    assert frame is not None
    return frame


def state_profile(name):
    return next(state for state in PROFILE["states"] if state["name"] == name)


def anchor_area(anchor):
    left, top, right, bottom = anchor["search_roi"]
    return (slice(math.floor(top * 720), math.ceil(bottom * 720)),
            slice(math.floor(left * 1280), math.ceil(right * 1280)))


@pytest.fixture(scope="module")
def detector():
    return ScreenDetector(PROFILE_DIR)


def assert_unknown(detector, frame):
    result = detector.detect(frame)
    assert result.state is None and result.tap is None, result.details


@pytest.mark.parametrize("name", STATES)
@pytest.mark.parametrize("size", SIZES)
def test_diagnostic_states_have_one_explicit_classification(detector, name, size):
    result = detector.detect(cv2.resize(load_frame(name), size))
    assert result.state == name, result.details
    expected = TAPS.get(name)
    assert result.tap == (None if expected is None else tuple(round(v * dimension) for v, dimension in zip(expected, size)))
    assert sum(match["matched"] for match in result.details["matches"]) == 1


@pytest.mark.parametrize("name", STATES)
@pytest.mark.parametrize("size", SIZES)
def test_numbers_units_and_stage_art_do_not_decide_the_state(detector, name, size):
    frame = load_frame(name)
    # Keep only the fixed UI anchors. Rank/AP numbers, selected unit cards,
    # rewards and the entire remaining stage backdrop may all change.
    keep = np.zeros(frame.shape[:2], bool)
    for anchor in state_profile(name)["templates"]:
        keep[anchor_area(anchor)] = True
    changed = np.random.default_rng(20270101).integers(0, 255, frame.shape, dtype=np.uint8)
    changed[keep] = frame[keep]
    result = detector.detect(cv2.resize(changed, size))
    assert result.state == name, result.details


@pytest.mark.parametrize("name", STATES)
@pytest.mark.parametrize("brightness", [.5, .8, .85])
def test_dimmed_screens_fail_closed(detector, name, brightness):
    assert_unknown(detector, (load_frame(name) * brightness).astype(np.uint8))


ANCHORS = [(state, anchor["name"]) for state in STATES for anchor in state_profile(state)["templates"]]


@pytest.mark.parametrize("name,anchor_name", ANCHORS)
def test_missing_message_title_or_control_fails_closed(detector, name, anchor_name):
    frame = load_frame(name)
    anchor = next(anchor for anchor in state_profile(name)["templates"] if anchor["name"] == anchor_name)
    frame[anchor_area(anchor)] = 0
    assert_unknown(detector, frame)


@pytest.mark.parametrize("name", STATES)
def test_one_visible_anchor_cannot_identify_a_screen(detector, name):
    original = load_frame(name)
    for anchor in state_profile(name)["templates"]:
        frame = np.zeros_like(original)
        frame[anchor_area(anchor)] = original[anchor_area(anchor)]
        assert_unknown(detector, frame)


@pytest.mark.parametrize("other", ["sortie_confirm", "sortie_download", "update_required"])
def test_terrain_controls_cannot_authorize_an_unrelated_dialog(detector, other):
    frame = load_frame("sortie_terrain")
    # Preserve the blue sortie and cancel buttons but remove the terrain text.
    frame[205:278, 450:830] = frame[205, 450]
    # A recognisable fragment from another dialog still cannot grant sortie.
    source = load_frame(other)
    body = next(anchor for anchor in state_profile(other)["templates"] if anchor["name"] == "body")
    source_body = source[anchor_area(body)]
    height, width = source_body.shape[:2]
    frame[205:205 + height, 450:450 + width] = source_body
    assert_unknown(detector, frame)


@pytest.mark.parametrize("name", ["reward", "loot-live-reward", "battle_intro", "battle-intro-stage3-normal", "sortie_confirm", "sortie_download", "prepare", "sortie", "battle"])
def test_existing_pages_never_become_a_new_state(detector, name):
    result = detector.detect(load_frame(name))
    assert result.state not in STATES, result.details


def test_rank_prompt_can_pulse_while_title_remains_visible(detector):
    frame = load_frame("rank_up")
    area = anchor_area(next(anchor for anchor in state_profile("rank_up")["templates"] if anchor["name"] == "button"))
    frame[area] = (frame[area] * .55).astype(np.uint8)
    result = detector.detect(frame)
    assert result.state == "rank_up" and result.tap == (640, 648), result.details


@pytest.mark.parametrize("name", ["sortie_terrain", "rank_up", "network_retry"])
def test_action_states_still_require_tap_coordinates(tmp_path, name):
    profile_dir = tmp_path / "profile"
    shutil.copytree(PROFILE_DIR, profile_dir)
    path = profile_dir / "profile.json"
    profile = json.loads(path.read_text(encoding="utf-8"))
    next(state for state in profile["states"] if state["name"] == name)["tap"] = None
    path.write_text(json.dumps(profile), encoding="utf-8")
    with pytest.raises(ValueError, match="只有 battle"):
        ScreenDetector(profile_dir)


@pytest.mark.parametrize("name", ["update_required", "reward_blocked", "date_changed", "other_login", "loading"])
@pytest.mark.parametrize("tap", [None, [.5, .5]])
def test_stop_states_cannot_supply_coordinates_even_from_edited_profiles(tmp_path, name, tap):
    profile_dir = tmp_path / "profile"
    shutil.copytree(PROFILE_DIR, profile_dir)
    path = profile_dir / "profile.json"
    profile = json.loads(path.read_text(encoding="utf-8"))
    next(state for state in profile["states"] if state["name"] == name)["tap"] = tap
    path.write_text(json.dumps(profile), encoding="utf-8")
    result = ScreenDetector(profile_dir).detect(load_frame(name))
    assert result.state == name and result.tap is None, result.details


def test_blank_frame_and_wrong_aspect_fail_closed(detector):
    assert_unknown(detector, np.zeros((720, 1280, 3), np.uint8))
    assert_unknown(detector, cv2.resize(load_frame("sortie_terrain"), (1280, 800)))


@pytest.mark.parametrize("brightness", [.8, .85])
@pytest.mark.parametrize("name,anchor_name", [pair for pair in ANCHORS if pair != ("rank_up", "button")])
def test_individually_dimmed_fixed_anchors_fail_closed(detector, name, anchor_name, brightness):
    frame = load_frame(name)
    anchor = next(anchor for anchor in state_profile(name)["templates"] if anchor["name"] == anchor_name)
    area = anchor_area(anchor)
    frame[area] = (frame[area] * brightness).astype(np.uint8)
    assert_unknown(detector, frame)


@pytest.mark.parametrize("donor", ["sortie_terrain", "date_changed", "other_login", "update_required"])
def test_retry_controls_cannot_authorize_other_messages(detector, donor):
    frame = load_frame("network_retry")
    frame[287:405, 440:840] = (196, 194, 203)
    source = load_frame(donor)
    body = next(anchor for anchor in state_profile(donor)["templates"] if anchor["name"] == "body")
    patch = source[anchor_area(body)]
    height, width = patch.shape[:2]
    frame[300:300 + height, 440:440 + width] = patch
    assert_unknown(detector, frame)


def test_network_error_code_100_is_required_for_retry(detector):
    frame = load_frame("network_retry")
    # Retain "错误代码" and all controls, but remove the numeric error code.
    frame[302:333, 673:722] = frame[302, 722]
    assert_unknown(detector, frame)


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("digits", ["000", "101", "110", "10 "])
def test_nearby_or_incomplete_codes_never_authorize_retry(detector, size, digits):
    original = load_frame("network_retry")
    frame = original.copy()
    for index, digit in enumerate(digits):
        left = 674 + index * 15
        if digit == " ":
            frame[302:332, left:left + 15] = original[302, 724]
        else:
            source = 674 if digit == "1" else 689
            frame[302:332, left:left + 15] = original[302:332, source:source + 15]
    assert_unknown(detector, cv2.resize(frame, size))


@pytest.mark.parametrize("backdrop", [(12, 20, 35), (50, 75, 100), (80, 50, 35)])
def test_loading_ignores_stage_art_inside_its_small_anchor_regions(detector, backdrop):
    frame = load_frame("loading")
    header = frame[670:704, 1107:1239]
    header[header.max(axis=2) < 170] = backdrop
    spinner = frame[666:708, 1062:1104]
    blue = spinner[:, :, 0].astype(float)
    other = np.maximum(spinner[:, :, 1], spinner[:, :, 2]).astype(float)
    spinner[blue - other <= 15] = backdrop
    result = detector.detect(frame)
    assert result.state == "loading" and result.tap is None, result.details


@pytest.mark.parametrize("misuse", ["wrong_state", "wrong_anchor", "weak_threshold", "no_blue"])
def test_blue_loading_icon_cannot_be_used_as_a_generic_matcher(tmp_path, misuse):
    profile_dir = tmp_path / "profile"
    shutil.copytree(PROFILE_DIR, profile_dir)
    path = profile_dir / "profile.json"
    profile = json.loads(path.read_text(encoding="utf-8"))
    loading = next(state for state in profile["states"] if state["name"] == "loading")
    spinner = next(anchor for anchor in loading["templates"] if anchor["name"] == "spinner")
    if misuse == "wrong_state":
        loading["name"] = "other"
        loading["tap"] = [.5, .5]
    elif misuse == "wrong_anchor":
        spinner["name"] = "button"
    elif misuse == "weak_threshold":
        spinner["threshold"] = .6
    else:
        cv2.imwrite(str(profile_dir / spinner["path"]), np.full((42, 42, 3), 130, np.uint8))
    path.write_text(json.dumps(profile), encoding="utf-8")
    with pytest.raises(ValueError):
        ScreenDetector(profile_dir)
