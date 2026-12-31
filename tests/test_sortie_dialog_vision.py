from pathlib import Path

import cv2
import numpy as np
import pytest

from gget_runner.vision import ScreenDetector


ROOT = Path(__file__).resolve().parents[1]
REFERENCES = ROOT / "tests/fixtures/references"


@pytest.fixture(scope="module")
def detector():
    return ScreenDetector(ROOT / "assets/profiles/default")


def screenshot(name):
    return cv2.imdecode(np.frombuffer((REFERENCES / f"{name}.png").read_bytes(), np.uint8), cv2.IMREAD_COLOR)


@pytest.mark.parametrize("name,y", [("sortie_confirm", .921), ("sortie_download", .787)])
@pytest.mark.parametrize("size", [(640, 360), (960, 540), (1280, 720), (1920, 1080)])
def test_known_dialogs_ignore_formation_art_and_download_size(detector, name, y, size):
    frame = screenshot(name)
    # The selected units or the number of MB must never decide what to click.
    rows = slice(230, 334) if name == "sortie_confirm" else slice(286, 316)
    frame[rows, 460:815] = (168, 178, 196)
    result = detector.detect(cv2.resize(frame, size))
    assert result.state == name
    assert result.tap == (round(size[0] * .598), round(size[1] * y))


@pytest.mark.parametrize("name,body_y,button_y", [("sortie_confirm", 110, 640), ("sortie_download", 251, 545)])
def test_ambiguous_or_covered_dialog_does_not_permit_a_click(detector, name, body_y, button_y):
    frame = screenshot(name)
    dimmed = (frame * .85).astype(np.uint8)
    assert detector.detect(dimmed).tap is None
    frame[body_y:body_y + 55, 470:817] = frame[body_y, 470]
    assert detector.detect(frame).tap is None
    frame = screenshot(name)
    frame[button_y:button_y + 45, 710:820] = (130, 130, 130)
    assert detector.detect(frame).tap is None
