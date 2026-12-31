from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from gget_runner.adb import AdbTimeoutError
from test_core import PAGES, TAPS, cycle, make_runner, repeated


TIMEOUT = object()


def scripted_captures(adb, outcomes, on_timeout=None):
    outcomes = iter(outcomes)
    attempts = []

    def screenshot():
        outcome = next(outcomes)
        attempts.append((outcome, adb.checks, tuple(adb.taps)))
        if outcome is TIMEOUT:
            if on_timeout:
                on_timeout()
            raise AdbTimeoutError("screencap timed out")
        return np.full((18, 32, 3), PAGES.index(outcome), dtype=np.uint8)

    adb.screenshot = screenshot
    return attempts


def test_capture_recovery_requires_fresh_stable_frames_and_foreground_check(tmp_path):
    runner, adb, events = make_runner(tmp_path, [])
    attempts = scripted_captures(
        adb, ["prepare", TIMEOUT, "prepare", "prepare"] + cycle()[2:])
    runner.run()

    assert runner.completed == 1
    assert not any(event.kind == "error" for event in events)
    assert any("截图超时" in event.message for event in events)
    assert any("截图恢复" in event.message for event in events)
    # The first recovered sample cannot complete the pre-timeout stable pair.
    first_state = next(index for index, event in enumerate(events) if event.kind == "state")
    assert sum(event.kind == "frame" for event in events[:first_state]) == 3
    assert attempts[3][2] == ()
    # The refreshed focus query must happen before a recovered frame, before
    # the independently required query immediately preceding the eventual tap.
    assert attempts[2][1] == attempts[1][1] + 1
    assert adb.taps == [TAPS[state] for state in
                        ("prepare", "sortie", "battle_intro", "score", "experience")]


def test_capture_success_resets_retry_budget_and_preserves_completed_rounds(tmp_path):
    runner, adb, events = make_runner(tmp_path, [], rounds=2)
    battle_pages = ["battle", TIMEOUT, TIMEOUT, "battle", "battle", None,
                    TIMEOUT, TIMEOUT, None]
    attempts = scripted_captures(
        adb, cycle() + battle_pages + repeated("score", "experience", "reward"))
    runner.run()

    assert runner.completed == 2
    assert [event.completed for event in events if event.kind == "progress"] == [1, 2]
    assert not any(event.kind == "error" for event in events)
    timeout_logs = [event for event in events if "截图超时" in event.message]
    assert len(timeout_logs) == 4
    assert all(event.completed == 1 for event in timeout_logs)
    assert sum("截图恢复" in event.message for event in events) == 2
    first_battle = len(cycle())
    # Neither captures nor retries during the second battle may send input.
    battle_taps = attempts[first_battle][2]
    assert all(attempt[2] == battle_taps for attempt in
               attempts[first_battle:first_battle + len(battle_pages)])
    assert adb.taps == [TAPS[state] for state in
                        ("prepare", "sortie", "battle_intro", "score", "experience",
                         "reward", "score", "experience")]


@pytest.mark.parametrize("in_battle", [False, True], ids=["transition", "battle"])
def test_failed_capture_time_does_not_consume_watchdog(tmp_path, monkeypatch, in_battle):
    from gget_runner import runner as runner_module

    clock = [1000.0]
    monkeypatch.setattr(runner_module.time, "monotonic", lambda: clock[0])
    runner, adb, events = make_runner(tmp_path, [], transition_timeout=.05,
                                    battle_timeout=.05, foreground_interval=100)
    runner._sleep = lambda: clock.__setitem__(0, clock[0] + .001)

    def slow_timeout():
        clock[0] += 10

    if in_battle:
        pages = repeated("battle") + [None, TIMEOUT, TIMEOUT, None]
        pages += repeated("score", "experience", "reward")
    else:
        pages = ["prepare", TIMEOUT, TIMEOUT] + cycle()
    scripted_captures(adb, pages, slow_timeout)
    runner.run()

    assert clock[0] >= 1020
    assert runner.completed == 1
    assert not any(event.kind == "error" for event in events)


def test_three_capture_timeouts_stop_and_diagnostic_retains_last_frame(tmp_path):
    runner, adb, events = make_runner(tmp_path, [])
    attempts = scripted_captures(adb, ["prepare", TIMEOUT, TIMEOUT, TIMEOUT])
    runner.run()

    assert len(attempts) == 4
    assert not runner.running and runner.completed == 0 and adb.taps == []
    errors = [event for event in events if event.kind == "error"]
    assert len(errors) == 1 and "截图连续3次超时" in errors[0].message
    report = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))
    assert report["completed"] == 0
    assert report["detection"]["state"] == "prepare"
    image_path = tmp_path / report["screenshot"]
    saved = cv2.imdecode(np.frombuffer(image_path.read_bytes(), dtype=np.uint8),
                         cv2.IMREAD_COLOR)
    assert np.array_equal(saved, np.full((18, 32, 3), PAGES.index("prepare"), dtype=np.uint8))


def test_stop_during_capture_recovery_prevents_next_retry(tmp_path):
    runner = None

    def receive(event):
        if "截图超时" in event.message:
            runner.stop()

    runner, adb, events = make_runner(tmp_path, [], receive, poll_interval=10)
    attempts = scripted_captures(adb, ["prepare", TIMEOUT, "prepare", "prepare"])
    runner.run()

    assert len(attempts) == 2
    assert not runner.running and adb.taps == []
    assert events[-1].kind == "finished" and events[-1].message == "已停止"
    assert not any(event.kind == "error" for event in events)
