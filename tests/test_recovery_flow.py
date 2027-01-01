"""Replay launch, settlement, and interruption flows without sending device input."""
from pathlib import Path
import subprocess
import threading

import cv2
import numpy as np
import pytest

from gget_runner import runner as runner_module
from gget_runner.adb import AdbClient, AdbDisconnectedError
from gget_runner.loot import LootReader
from gget_runner.runner import BotRunner, RunConfig
from gget_runner.vision import ScreenDetector
from test_core import FakeAdb, FakeLootReader, TAPS, cycle, make_runner, repeated


@pytest.mark.parametrize("start", ["score", "rank_up", "experience", "reward"])
def test_open_settlement_starts_next_battle_without_crediting_old_loot(tmp_path, start):
    old = ["score", "rank_up", "experience", "reward"]
    old = old[old.index(start):]
    reader = FakeLootReader()
    pages = repeated(*old, copies=4) + cycle(False)
    runner, adb, events = make_runner(tmp_path, pages, loot_reader=reader)
    runner.run()
    assert adb.taps == [TAPS[s] for s in old + ["battle_intro", "score", "experience"]]
    assert reader.reads == ["reward"] and runner.completed == 1
    assert [e.completed for e in events if e.kind == "progress"] == [1]
    assert any("下一战" in e.message for e in events)
    assert not any(e.kind == "error" for e in events)


@pytest.mark.parametrize("phase", [("rank_up", "experience"), ("experience", "rank_up"), ("rank_up",)])
def test_rank_is_optional_and_clicked_at_most_once(tmp_path, phase):
    pages = repeated("battle", "score") + repeated(*phase, copies=6) + repeated("reward")
    runner, adb, events = make_runner(tmp_path, pages)
    runner.run()
    assert runner.completed == 1 and adb.taps == [TAPS[s] for s in ("score", *phase)]
    assert not any(e.kind == "error" for e in events)


def test_optional_prompts_are_scoped_to_launch_and_settlement(tmp_path):
    pages = repeated("sortie", "sortie_terrain", "sortie_download", "sortie_confirm",
                     "sortie_terrain", "battle_intro", "rank_up", "battle", "sortie_terrain",
                     "score", "experience", "reward", "sortie_terrain", "battle", "score",
                     "rank_up", "experience", "reward")
    runner, adb, events = make_runner(tmp_path, pages, rounds=2)
    runner.run()
    assert runner.completed == 2
    assert adb.taps == [TAPS[s] for s in ("sortie", "sortie_terrain", "sortie_download",
        "sortie_confirm", "battle_intro", "score", "experience", "reward", "sortie_terrain",
        "score", "rank_up", "experience")]
    assert not any(e.kind == "error" for e in events)


def test_blocked_reward_still_completes_final_target(tmp_path):
    reader = FakeLootReader()
    pages = repeated("battle", "score", "experience", "reward_blocked")
    runner, adb, events = make_runner(tmp_path, pages, loot_reader=reader)
    runner.run()
    assert reader.reads == ["reward_blocked"] and runner.completed == 1
    assert adb.taps == [TAPS["score"], TAPS["experience"]]
    assert "目标" in events[-1].message
    assert not any(e.kind in {"error", "interrupted", "paused"} for e in events)


def test_blocked_reward_then_repeat_on_resume_never_recounts(tmp_path):
    reader = FakeLootReader()
    pages = repeated("battle", "score", "experience", "reward_blocked", "reward_blocked",
                     "reward", "battle", "score", "experience", "reward")

    def receive(event):
        if event.kind == "paused":
            runner.resume()

    runner, adb, events = make_runner(tmp_path, pages, receive, loot_reader=reader,
                                      rounds=2, pause_on_interruption=True)
    runner.run()
    assert [e.completed for e in events if e.kind == "paused"] == [1, 1]
    assert [e.completed for e in events if e.kind == "loot"] == [1, 2]
    assert reader.reads == ["reward_blocked", "reward"]
    assert TAPS["reward_blocked"] not in adb.taps and adb.taps.count(TAPS["reward"]) == 1
    assert not any(e.kind == "error" for e in events)


@pytest.mark.parametrize("reason", ["update_required", "date_changed", "other_login"])
def test_manual_recovery_reselects_stage_with_completed_rounds_preserved(tmp_path, reason):
    reader = FakeLootReader()
    pages = cycle() + repeated("battle", reason) + cycle()

    def receive(event):
        if event.kind == "paused":
            runner.resume()

    runner, adb, events = make_runner(tmp_path, pages, receive, rounds=2,
                                      loot_reader=reader, pause_on_interruption=True)
    runner.run()
    assert runner.completed == 2 and reader.reads == ["reward", "reward"]
    assert [(e.completed, e.state) for e in events if e.kind == "paused"] == [(1, reason)]
    assert adb.taps.count(TAPS["prepare"]) == 2 and TAPS[reason] not in adb.taps
    assert not any(e.kind == "error" for e in events)


def test_stop_while_automatically_paused_does_not_touch_device(tmp_path):
    signal = threading.Event()
    reader = FakeLootReader()
    runner, adb, events = make_runner(tmp_path, repeated("reward_blocked"),
        lambda event: signal.set() if event.kind == "paused" else None,
        loot_reader=reader, infinite=True, pause_on_interruption=True)
    runner.start()
    try:
        assert signal.wait(2) and runner.paused
    finally:
        runner.stop()
        runner.join(2)
    assert not runner.running and events[-1].message == "已停止"
    assert adb.position == 2 and not adb.taps and not reader.reads
    assert not runner.completed


@pytest.mark.parametrize("reason", ["reward_blocked", "update_required", "date_changed",
                                    "other_login", "network_retry"])
def test_cli_reports_interruption_instead_of_hanging_or_clicking_at_start(tmp_path, reason):
    runner, adb, events = make_runner(tmp_path, repeated(reason), infinite=True)
    runner.run()
    assert not adb.taps and not runner.completed and adb.position == 2
    assert events[-2].kind == "interrupted" and events[-2].state == reason
    assert not list(tmp_path.glob("error_*"))


def test_network_retry_preserves_battle_and_does_not_repeat_either_tap(tmp_path):
    pages = repeated("battle_intro", "battle") + repeated("network_retry", copies=5)
    pages += repeated("battle", "score", "experience", "reward")
    runner, adb, events = make_runner(tmp_path, pages)
    runner.run()
    assert runner.completed == 1 and not any(e.kind == "error" for e in events)
    assert adb.taps == [TAPS[s] for s in ("battle_intro", "network_retry", "score", "experience")]


def test_persistent_network_error_requires_manual_handling_after_one_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(runner_module, "RETRY_GRACE_SECONDS", .01)
    runner, adb, events = make_runner(tmp_path, repeated("battle", "network_retry"))
    runner.run()
    assert adb.taps == [TAPS["network_retry"]]
    assert events[-2].kind == "interrupted" and "100" in events[-2].message


@pytest.mark.parametrize("reason", ["network_retry", "battle"])
def test_settlement_after_manual_recovery_credits_the_interrupted_battle(tmp_path, monkeypatch, reason):
    monkeypatch.setattr(runner_module, "RETRY_GRACE_SECONDS", .01)
    reader = FakeLootReader()
    pages = repeated("battle") + repeated(reason, copies=80)

    def receive(event):
        if event.kind == "paused":
            adb.pages[adb.position:] = repeated("score", "experience", "reward")
            runner.resume()

    runner, adb, events = make_runner(tmp_path, pages, receive, loot_reader=reader,
                                      battle_timeout=.05, pause_on_interruption=True)
    runner.run()
    assert [e.state for e in events if e.kind == "paused"] == [reason]
    assert runner.completed == 1 and reader.reads == ["reward"]
    assert TAPS["battle"] not in adb.taps and TAPS["reward"] not in adb.taps
    assert not any(e.kind == "error" for e in events)


def test_loading_can_exceed_transition_timeout_but_cannot_authorize_a_battle(tmp_path, monkeypatch):
    clock = [0.]
    monkeypatch.setattr(runner_module.time, "monotonic", lambda: clock[0])
    pages = repeated("sortie") + repeated("loading", copies=25)
    for recovery in [True, False]:
        runner, adb, events = make_runner(tmp_path, pages + (cycle(False) if recovery else []),
                                          transition_timeout=.1, battle_timeout=.5)
        runner._sleep = lambda: clock.__setitem__(0, clock[0] + .01)
        runner.run()
        assert TAPS["loading"] not in adb.taps
        assert sum(e.kind == "state" and e.state == "loading" for e in events) == 1
        if recovery:
            assert runner.completed == 1 and not any(e.kind == "error" for e in events)
        else:
            assert not runner.completed and adb.taps == [TAPS["sortie"]]
            assert any(e.kind == "error" and "加载超时" in e.message for e in events)


def test_real_terrain_rank_and_blocked_reward_screens_in_one_battle(tmp_path):
    root = Path(__file__).resolve().parents[1]
    detector = ScreenDetector(root / "assets" / "profiles" / "default")
    pages = ["sortie", "sortie_terrain", "battle_intro", "battle", "score",
             "rank_up", "experience", "reward_blocked"]
    frames = {}
    for name in pages:
        path = root / "tests" / "fixtures" / "references" / f"{name}.png"
        frames[name] = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    stream = iter(repeated(*pages))
    adb, events = FakeAdb([]), []
    adb.screenshot = lambda: frames[next(stream)]
    config = RunConfig(poll_interval=.001, action_cooldown=0, transition_timeout=5,
                       battle_timeout=5, diagnostics_dir=tmp_path)
    runner = BotRunner(adb, detector, config, events.append, loot_reader=LootReader())
    runner.run()
    assert runner.completed == 1 and "目标" in events[-1].message
    assert adb.taps == [detector.detect(frames[s]).tap for s in pages if s not in {"battle", "reward_blocked"}]
    loot, = [e.loot for e in events if e.kind == "loot"]
    assert [drop.quantity for drop in loot.drops] == [1, 2, 1, 2000, 2, 2, 1]


def test_unexpected_stage_return_waits_for_manual_selection(tmp_path):
    def receive(event):
        if event.kind == "paused":
            assert not adb.taps and runner.completed == 0
            runner.resume()

    pages = repeated("battle", "prepare") + cycle()
    runner, adb, events = make_runner(tmp_path, pages, receive, pause_on_interruption=True)
    runner.run()
    assert [e.state for e in events if e.kind == "paused"] == ["stage_returned"]
    assert runner.completed == 1 and adb.taps.count(TAPS["prepare"]) == 1


@pytest.mark.parametrize("message", [b"error: device 'emulator-5554' not found\r\n",
                                     b"error: device offline", b"error: no devices/emulators found"])
def test_offline_status_has_a_specific_error_type(monkeypatch, message):
    monkeypatch.setattr(subprocess, "run", lambda args, **kw: subprocess.CompletedProcess(
        args, 4294967295, b"", message))
    with pytest.raises(AdbDisconnectedError):
        AdbClient("adb", "emulator-5554").screenshot()


@pytest.mark.parametrize("interrupted_read", ["capture", "focus"])
def test_read_disconnect_resumes_same_device_without_stale_tap(tmp_path, interrupted_read):
    def receive(event):
        if event.kind == "paused":
            runner.resume()

    reader = FakeLootReader()
    pages = cycle() + repeated("battle", "score", "experience", "reward")
    runner, adb, events = make_runner(tmp_path, pages, receive, rounds=2,
                                      loot_reader=reader, pause_on_interruption=True)
    capture, foreground = adb.screenshot, adb.is_game_foreground
    disconnected = False

    def maybe_fail():
        nonlocal disconnected
        if not disconnected and adb.position == len(cycle()) + 4:
            disconnected = True
            raise AdbDisconnectedError("device offline")

    def screenshot():
        if interrupted_read == "capture":
            maybe_fail()
        return capture()

    def check():
        if interrupted_read == "focus":
            maybe_fail()
        return foreground()

    adb.screenshot, adb.is_game_foreground = screenshot, check
    runner.run()
    assert [(e.state, e.completed) for e in events if e.kind == "paused"] == [("device_offline", 1)]
    assert runner.completed == 2 and reader.reads == ["reward", "reward"]
    assert adb.taps.count(TAPS["score"]) == (2 if interrupted_read == "capture" else 1)
    assert adb.taps.count(TAPS["reward"]) == 1 and not any(e.kind == "error" for e in events)


def test_disconnected_tap_is_never_replayed(tmp_path):
    runner, adb, events = make_runner(tmp_path, cycle(), pause_on_interruption=True)

    def tap(x, y):
        adb.taps.append((x, y))
        raise AdbDisconnectedError("device offline")

    adb.tap = tap
    runner.run()
    assert adb.taps == [TAPS["prepare"]]
    assert any(e.kind == "error" and "offline" in e.message for e in events)
    assert not any(e.kind == "paused" for e in events)
