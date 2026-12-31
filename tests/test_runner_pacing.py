"""Exercise production pacing without waiting for a real device or wall clock."""
from dataclasses import replace

import numpy as np

from gget_runner import runner as runner_module
from gget_runner.runner import BotRunner, RunConfig
from gget_runner.vision import Detection


def test_default_pacing_advances_faster_with_stable_frames_and_battle_guards(tmp_path, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(runner_module.time, "monotonic", lambda: clock[0])
    states = ("prepare", "sortie", "battle_intro", "battle", "score", "experience", "reward")

    def run_cycle(config):
        clock[0] = 0.0
        events = []
        frames = []
        taps = []

        class Adb:
            state = "prepare"
            battle_started = None
            foreground_checks = 0

            def is_game_foreground(self):
                self.foreground_checks += 1
                return True

            def screenshot(self):
                # Include a small capture cost: polling sleeps add to device work.
                clock[0] += 0.05
                if self.state == "battle" and clock[0] - self.battle_started >= 2.5:
                    self.state = "score"
                frames.append(self.state)
                return np.full((2, 2, 3), states.index(self.state), dtype=np.uint8)

            def tap(self, x, y):
                assert self.state != "battle"
                assert frames[-config.stable_frames:] == [self.state] * config.stable_frames
                taps.append((self.state, clock[0]))
                self.state = states[states.index(self.state) + 1]
                if self.state == "battle":
                    self.battle_started = clock[0]

        class Detector:
            def detect(self, frame):
                state = states[int(frame[0, 0, 0])]
                return Detection(state, 0.99, None if state == "battle" else (1, 1), {})

        adb = Adb()
        runner = BotRunner(adb, Detector(), config, events.append)
        runner._sleep = lambda: clock.__setitem__(0, clock[0] + config.poll_interval)
        runner.run()
        assert runner.completed == 1
        assert not any(event.kind == "error" for event in events)
        assert [state for state, _ in taps] == ["prepare", "sortie", "battle_intro", "score", "experience"]
        assert all(later[1] - earlier[1] >= config.action_cooldown for earlier, later in zip(taps, taps[1:]))
        assert adb.foreground_checks >= len(taps) + 1
        assert "battle" in frames
        return clock[0]

    config = RunConfig(diagnostics_dir=tmp_path)
    elapsed = run_cycle(config)
    previous_elapsed = run_cycle(replace(config, poll_interval=1.0, action_cooldown=1.5))
    assert elapsed < previous_elapsed / 2
