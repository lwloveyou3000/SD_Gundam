from pathlib import Path
import json
import shutil

import cv2
import numpy as np
import pytest

from gget_runner.vision import ScreenDetector

ROOT = Path(__file__).resolve().parents[1]
REFERENCES = ROOT / "tests" / "fixtures" / "references"


@pytest.fixture(scope="module")
def detector():
    return ScreenDetector(ROOT / "assets" / "profiles" / "default")


def load(name):
    return cv2.imdecode(np.frombuffer((REFERENCES / (name + ".png")).read_bytes(), np.uint8), cv2.IMREAD_COLOR)


@pytest.mark.parametrize("name", ["battle_intro", "battle-intro-stage3-peak", "battle-intro-stage3-normal"])
@pytest.mark.parametrize("size", [(640, 360), (960, 540), (1280, 720), (1920, 1080)])
def test_old_and_new_stage_intro_prompts_remain_clickable(detector, name, size):
    result = detector.detect(cv2.resize(load(name), size))
    assert result.state == "battle_intro"
    assert result.tap == (round(size[0] * .5), round(size[1] * .9))


@pytest.mark.parametrize("name", ["battle_intro", "battle-intro-stage3-peak", "battle-intro-stage3-normal"])
@pytest.mark.parametrize("brightness", [.4, .6, .8])
def test_dimmed_intro_is_not_clicked(detector, name, brightness):
    frame = (load(name).astype(float) * brightness).astype(np.uint8)
    result = detector.detect(frame)
    assert result.state != "battle_intro" and result.tap is None


@pytest.mark.parametrize("region", [(400, 598, 900, 700), (920, 0, 1100, 80)])
def test_missing_prompt_or_auto_header_does_not_click(detector, region):
    frame = load("battle-intro-stage3-peak")
    x1, y1, x2, y2 = region
    frame[y1:y2, x1:x2] = 0
    result = detector.detect(frame)
    assert result.state != "battle_intro" and result.tap is None


@pytest.mark.parametrize("name", ["prepare", "sortie", "sortie-space", "score", "experience", "reward", "battle", "battle-chance-step"])
def test_other_stages_never_become_tap_intro(detector, name):
    assert detector.detect(load(name)).state != "battle_intro"


def test_tap_remains_visible_over_a_different_background(detector):
    frame = load("battle_intro")
    region = frame[597:692, 409:896]
    y, x = np.ogrid[:95, :487]
    backdrop = .15 * x + .93 * y
    region[:] = np.clip(region.astype(np.float32) + backdrop[..., None], 0, 255).astype(np.uint8)
    assert detector.detect(frame).state == "battle_intro"
    # The same bright backdrop without the full prompt cannot authorize a tap.
    frame[625:675, 545:646] = 140
    assert detector.detect(frame).tap is None


@pytest.mark.parametrize("case", ["wrong_state", "pulse_header", "low_threshold", "not_boolean", "missing_button", "dark_template"])
def test_foreground_header_cannot_bypass_its_safety_constraints(tmp_path, case):
    profile_dir = tmp_path / "profile"
    shutil.copytree(ROOT / "assets/profiles/default", profile_dir)
    path = profile_dir / "profile.json"
    profile = json.loads(path.read_text(encoding="utf-8"))
    intro = next(state for state in profile["states"] if state["name"] == "battle_intro")
    header = next(anchor for anchor in intro["templates"] if anchor["name"] == "header")
    if case == "wrong_state":
        profile["states"][0]["templates"][1]["foreground_only"] = True
    elif case == "pulse_header":
        header["allow_pulse"] = True
    elif case == "low_threshold":
        header["threshold"] = .75
    elif case == "not_boolean":
        header["foreground_only"] = "yes"
    elif case == "missing_button":
        intro["templates"] = [header]
    else:
        template = cv2.imdecode(np.frombuffer((profile_dir / header["path"]).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        ok, encoded = cv2.imencode(".png", (template * .5).astype(np.uint8))
        assert ok
        encoded.tofile(str(profile_dir / header["path"]))
    path.write_text(json.dumps(profile), encoding="utf-8")
    with pytest.raises(ValueError):
        ScreenDetector(profile_dir)
