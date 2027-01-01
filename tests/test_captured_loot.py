from pathlib import Path

import cv2
import numpy as np
import pytest

from gget_runner.loot import LootLedger, LootReader, LootSnapshot


REFERENCES = Path(__file__).resolve().parent / "fixtures" / "references"


def load(name="reward_blocked.png"):
    frame = cv2.imdecode(np.frombuffer((REFERENCES / name).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    assert frame is not None
    return frame


@pytest.mark.parametrize("size", [(1280, 720), (960, 540), (1920, 1080)])
def test_blocked_repeat_reward_includes_one_captured_unit_and_existing_items(size):
    reader = LootReader()
    snapshot = reader.read(cv2.resize(load(), size))
    assert [drop.quantity for drop in snapshot.drops] == [1, 2, 1, 2000, 2, 2, 1]
    assert snapshot.warnings == ()
    assert snapshot.drops[1].item_id == snapshot.drops[4].item_id
    assert snapshot.drops[3].item_id == "coin"
    ledger = LootLedger()
    assert ledger.record_round(1, snapshot)
    assert not ledger.record_round(1, snapshot)
    assert ledger.coin_total == 2000
    assert [row.total_quantity for row in ledger.rows] == [1, 4, 1, 2000, 2, 1]


def test_capture_label_is_required_before_a_level_card_counts_as_one():
    reader = LootReader()
    frame = load()
    frame[267:288, 60:165] = 25
    snapshot = reader.read(frame)
    assert len(snapshot.drops) == 7
    assert snapshot.drops[0].quantity is None
    assert len(snapshot.warnings) == 1
    assert [drop.quantity for drop in snapshot.drops[1:]] == [2, 1, 2000, 2, 2, 1]


def test_capture_label_does_not_turn_an_ordinary_unknown_quantity_into_one():
    reader = LootReader()
    frame = load("reward.png")
    frame[267:288, 60:165] = load()[267:288, 60:165]
    frame[232:255, 68:156] = 25
    snapshot = reader.read(frame)
    assert len(snapshot.drops) == 6
    assert snapshot.drops[0].quantity is None
    assert len(snapshot.warnings) == 1


def test_capture_label_and_level_without_a_card_frame_do_not_create_a_reward():
    reader = LootReader()
    frame = load()
    frame[156:262, 58:164] = 25
    snapshot = reader.read(frame)
    assert [drop.quantity for drop in snapshot.drops] == [2, 1, 2000, 2, 2, 1]
    assert snapshot.warnings == ()


def test_capture_singleton_does_not_depend_on_quantity_ocr_or_hide_other_unknowns():
    reader = LootReader()
    reader._ocr = lambda *args, **kwargs: ([["55", 0.4]], [0.001])
    snapshot = reader.read(load())
    assert [drop.quantity for drop in snapshot.drops] == [1, None, None, None, None, None, None]
    assert len(snapshot.warnings) == 6


@pytest.mark.parametrize("name", ["prepare.png", "sortie.png", "score.png", "experience.png"])
def test_old_non_reward_pages_do_not_gain_capture_records(name):
    reader = LootReader()
    assert reader.read(load(name)) == LootSnapshot()
    assert reader._ocr is None
