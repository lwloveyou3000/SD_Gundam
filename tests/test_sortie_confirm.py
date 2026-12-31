"""Only the known sortie confirmation may follow an authorized launch action."""
from dataclasses import replace

import numpy as np
import pytest

from gget_runner import runner as runner_module
from gget_runner.adb import AdbTimeoutError
from gget_runner.runner import BotRunner, RunConfig
from gget_runner.vision import Detection


STATES = (None, "prepare", "sortie", "sortie_confirm", "sortie_download", "battle_intro", "battle", "score", "experience", "reward")


def repeated(*states, copies=2):
    return [state for state in states for _ in range(copies)]


def run_pages(tmp_path, monkeypatch, pages, callback=None, **config_changes):
    clock = [0.0]
    monkeypatch.setattr(runner_module.time, "monotonic", lambda: clock[0])
    events = []

    class Adb:
        position = 0
        foreground = True
        timeout_confirm_once = False
        taps = None

        def __init__(self):
            self.taps = []

        def is_game_foreground(self):
            if self.timeout_confirm_once and pages[min(self.position - 1, len(pages) - 1)] == "sortie_confirm":
                self.timeout_confirm_once = False
                raise AdbTimeoutError("window timeout")
            return self.foreground

        def screenshot(self):
            state = pages[min(self.position, len(pages) - 1)]
            self.position += 1
            return np.full((2, 2, 3), STATES.index(state), dtype=np.uint8)

        def tap(self, x, y):
            self.taps.append(STATES[x])

    class Detector:
        def detect(self, frame):
            state = STATES[int(frame[0, 0, 0])]
            return Detection(state, 0.99, (STATES.index(state), 1) if state else None, {})

    adb = Adb()

    def on_event(event):
        events.append(event)
        if callback:
            callback(runner, adb, event)

    config = replace(RunConfig(poll_interval=.01, action_cooldown=0, transition_timeout=.2,
                               battle_timeout=.5, diagnostics_dir=tmp_path), **config_changes)
    runner = BotRunner(adb, Detector(), config, on_event)
    runner._sleep = lambda: clock.__setitem__(0, clock[0] + config.poll_interval)
    runner.run()
    return runner, adb, events


def test_sortie_confirmation_is_clicked_once_then_completes(tmp_path, monkeypatch):
    pages = repeated("sortie") + repeated("sortie_confirm", copies=6) + repeated("battle_intro", "score", "experience", "reward")
    runner, adb, events = run_pages(tmp_path, monkeypatch, pages)
    assert runner.completed == 1
    assert adb.taps == ["sortie", "sortie_confirm", "battle_intro", "score", "experience"]
    assert not any(event.kind == "error" for event in events)


@pytest.mark.parametrize("pages, expected_taps", [
    (repeated("sortie_confirm"), []),
    (repeated("sortie_download"), []),
    (repeated("prepare", "sortie_confirm"), ["prepare"]),
    (repeated("prepare", "sortie_download"), ["prepare"]),
    (repeated("battle_intro", "sortie_confirm"), ["battle_intro"]),
])
def test_confirmation_without_pending_sortie_is_rejected(tmp_path, monkeypatch, pages, expected_taps):
    runner, adb, events = run_pages(tmp_path, monkeypatch, pages)
    assert runner.completed == 0 and adb.taps == expected_taps
    assert any(event.kind == "error" for event in events)


def test_single_frame_confirmation_does_not_trigger_input(tmp_path, monkeypatch):
    pages = repeated("sortie") + ["sortie_confirm", None] + repeated("battle_intro", "score", "experience", "reward")
    runner, adb, events = run_pages(tmp_path, monkeypatch, pages)
    assert runner.completed == 1 and "sortie_confirm" not in adb.taps
    assert not any(event.kind == "error" for event in events)


@pytest.mark.parametrize("recovery", ["pause", "foreground_timeout"])
def test_pending_confirmation_survives_recovery(tmp_path, monkeypatch, recovery):
    recovered = []

    def callback(runner, adb, event):
        if event.kind == "state" and event.state == "sortie_confirm" and not recovered:
            recovered.append(True)
            if recovery == "pause":
                runner.pause()
            else:
                adb.timeout_confirm_once = True
        if event.kind == "paused":
            runner.resume()

    pages = repeated("sortie") + repeated("sortie_confirm", copies=8) + repeated("battle_intro", "score", "experience", "reward")
    runner, adb, events = run_pages(tmp_path, monkeypatch, pages, callback)
    assert recovered and runner.completed == 1
    assert adb.taps.count("sortie_confirm") == 1
    assert not any(event.kind == "error" for event in events)


def test_foreground_loss_prevents_confirmation_input(tmp_path, monkeypatch):
    def callback(runner, adb, event):
        if event.kind == "state" and event.state == "sortie_confirm":
            adb.foreground = False

    runner, adb, events = run_pages(tmp_path, monkeypatch, repeated("sortie", "sortie_confirm"), callback)
    assert runner.completed == 0 and adb.taps == ["sortie"]
    assert any(event.kind == "error" and "前台" in event.message for event in events)


def test_stale_confirmation_is_not_clicked_again(tmp_path, monkeypatch):
    runner, adb, events = run_pages(tmp_path, monkeypatch, repeated("sortie", "sortie_confirm"))
    assert runner.completed == 0 and adb.taps == ["sortie", "sortie_confirm"]
    assert any(event.kind == "error" and "超时" in event.message for event in events)


@pytest.mark.parametrize("pause_before_retry", [False, True])
def test_retry_reward_authorizes_the_same_confirmation(tmp_path, monkeypatch, pause_before_retry):
    def callback(runner, adb, event):
        if pause_before_retry and event.kind == "progress" and event.completed == 1:
            runner.pause()
        if event.kind == "paused":
            runner.resume()

    pages = repeated("battle_intro", "score", "experience") + repeated("reward", copies=6) + repeated("sortie_confirm", "battle_intro", "score", "experience", "reward")
    runner, adb, events = run_pages(tmp_path, monkeypatch, pages, callback, rounds=2)
    assert runner.completed == 2
    assert adb.taps.count("reward") == 1 and adb.taps.count("sortie_confirm") == 1
    assert not any(event.kind == "error" for event in events)


def test_confirmation_resets_the_transition_deadline(tmp_path, monkeypatch):
    pages = repeated("sortie") + repeated(None, copies=14) + repeated("sortie_confirm") + repeated(None, copies=14) + repeated("battle_intro", "score", "experience", "reward")
    runner, adb, events = run_pages(tmp_path, monkeypatch, pages)
    assert runner.completed == 1 and adb.taps.count("sortie_confirm") == 1
    assert not any(event.kind == "error" for event in events)


@pytest.mark.parametrize("prompts", [
    ("sortie_confirm", "sortie_download"),
    ("sortie_download", "sortie_confirm"),
])
def test_download_and_slot_confirmation_allow_either_order_with_long_download_wait(tmp_path, monkeypatch, prompts):
    pages = repeated("sortie", *prompts) + repeated(None, copies=35) + repeated("battle_intro", "score", "experience", "reward")
    runner, adb, events = run_pages(tmp_path, monkeypatch, pages)
    assert runner.completed == 1
    assert adb.taps == ["sortie", *prompts, "battle_intro", "score", "experience"]
    assert not any(event.kind == "error" for event in events)


def test_stale_download_is_never_clicked_twice_and_uses_long_watchdog(tmp_path, monkeypatch):
    runner, adb, events = run_pages(tmp_path, monkeypatch, repeated("sortie", "sortie_download"))
    assert runner.completed == 0 and adb.taps == ["sortie", "sortie_download"]
    assert adb.position >= 50
    assert any(event.kind == "error" and "下载后进入战斗超时" in event.message for event in events)


def test_retry_reward_authorizes_download(tmp_path, monkeypatch):
    pages = repeated("battle_intro", "score", "experience", "reward", "sortie_download", "battle", "score", "experience", "reward")
    runner, adb, events = run_pages(tmp_path, monkeypatch, pages, rounds=2)
    assert runner.completed == 2
    assert adb.taps.count("sortie_download") == 1 and "battle" not in adb.taps
    assert not any(event.kind == "error" for event in events)
