from pathlib import Path
import json

import cv2
import numpy as np
import pytest

from gget_runner.vision import ScreenDetector

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "assets" / "profiles" / "default"
REFERENCES = ROOT / "tests" / "fixtures" / "references"


def load(name):
    return cv2.imdecode(np.frombuffer((REFERENCES / (name + ".png")).read_bytes(), np.uint8), cv2.IMREAD_COLOR)


@pytest.fixture(scope="module")
def detector():
    return ScreenDetector(PROFILE)


@pytest.mark.parametrize("size", [(640, 360), (960, 540), (1280, 720), (1920, 1080)])
def test_attack_animation_without_turn_is_a_read_only_battle(detector, size):
    frame = cv2.resize(load("battle-chance-step"), size)
    result = detector.detect(frame)
    assert result.state == "battle" and result.tap is None
    battle = next(match for match in result.details["matches"] if match["state"] == "battle")
    assert not battle["groups"][0]["matched"] and battle["groups"][1]["matched"]


@pytest.mark.parametrize("region", [(920, 0, 1100, 75), (715, 112, 780, 155), (835, 112, 895, 155)])
def test_partial_combat_hud_cannot_confirm_battle(detector, region):
    frame = load("battle-chance-step")
    x1, y1, x2, y2 = region
    frame[y1:y2, x1:x2] = 0
    assert detector.detect(frame).state is None


@pytest.mark.parametrize("brightness", [0, .6, .8])
@pytest.mark.parametrize("size", [(640, 360), (960, 540), (1280, 720), (1920, 1080)])
def test_dimmed_attack_hud_does_not_confirm_battle(detector, brightness, size):
    frame = (cv2.resize(load("battle-chance-step"), size).astype(float) * brightness).astype(np.uint8)
    assert detector.detect(frame).state is None


@pytest.mark.parametrize("name", ["prepare", "sortie", "sortie-space", "battle_intro", "score", "experience", "reward"])
def test_other_pages_cannot_match_the_combat_hud_group(detector, name):
    expected = "sortie" if name == "sortie-space" else name
    result = detector.detect(load(name))
    assert result.state == expected
    battle = next(match for match in result.details["matches"] if match["state"] == "battle")
    assert not battle["matched"]


def test_original_turn_hud_remains_supported(detector):
    result = detector.detect(load("battle"))
    assert result.state == "battle" and result.tap is None


@pytest.mark.parametrize("case", ["action_page", "auto_only", "missing_auto", "duplicate_auto"])
def test_unsafe_alternate_groups_are_rejected(tmp_path, case):
    import shutil
    shutil.copytree(PROFILE, tmp_path / "profile")
    path = tmp_path / "profile" / "profile.json"
    profile = json.loads(path.read_text(encoding="utf-8"))
    battle = next(item for item in profile["states"] if item["name"] == "battle")
    if case == "action_page":
        profile["states"][0]["alternative_templates"] = battle["alternative_templates"]
    elif case == "auto_only":
        battle["alternative_templates"][0] = battle["alternative_templates"][0][:1]
    elif case == "missing_auto":
        battle["alternative_templates"][0][0]["name"] = "other"
    else:
        battle["alternative_templates"][0] = [battle["alternative_templates"][0][0]] * 3
    path.write_text(json.dumps(profile), encoding="utf-8")
    with pytest.raises(ValueError):
        ScreenDetector(path.parent)
