# Implementation contract

Lead owns assets/profiles/default/, reference preparation, app.py, launchers, requirements, README, integration and live validation. Core worker owns gget_runner/adb.py, vision.py, runner.py and tests/test_core.py. UI worker owns gget_runner/ui.py and settings.py. Workers must not modify other owners' files or operate the emulator UI.

## Core API

- `AdbClient(adb_path: str | Path, serial: str)`.
- `AdbClient.list_devices(adb_path)` returns `list[Device]`, each with `serial`, `state`, `model` strings.
- `adb.screenshot()` returns a BGR NumPy image. `adb.tap(x, y)` uses device pixels. `adb.is_game_foreground()` returns bool for `com.bandainamcoent.gget_WW`.
- `ScreenDetector(profile_dir: str | Path)` reads profile.json and relative template PNG files. `detect(bgr_frame)` returns `Detection(state: str | None, confidence: float, tap: tuple[int,int] | None, details: dict)`. Coordinates are in the original captured frame.
- `RunConfig(rounds=1, infinite=False, poll_interval=0.25, stable_frames=2, action_cooldown=0.5, transition_timeout=60.0, battle_timeout=900.0, diagnostics_dir=Path('logs'), foreground_interval=5.0, pause_on_interruption=False)`.
- `BotRunner(adb, detector, config, on_event)` provides `start()`, `run()` (synchronous), `stop()`, `pause()`, `resume()`, `join(timeout=None)`, `running` and `paused` properties. UI callbacks run on a background thread and must not call Tk.
- `RunEvent(kind, message='', state='', completed=0, frame=None, loot=None)` supports log, frame, state, progress, loot, finished, error, interrupted, paused and resumed events. Frames use BGR.

## Workflow

After a successful sortie or repeat click, accept `sortie_confirm`, `sortie_terrain` and `sortie_download` once each in any order. Confirmed downloads and `loading` use the longer launch deadline. Only `battle_intro` or a confirmed `battle` establishes credit for a new round. Starting on a score, rank, experience or reward screen advances that existing settlement without counting it. Accept `rank_up` once within settlement.

In the GUI, `reward_blocked` credits any earned reward before a pause or finite completion. Pause on `update_required`, `date_changed` and `other_login` and recheck the user's selected page on resume. Only the confirmed code-100 dialog may authorize `network_retry`, at most once per pending action. A persistent error or a confirmed battle at the battle deadline pauses the GUI without discarding earned totals. The CLI records an `interrupted` event for recognized manual prompts and exits. Read-only states cannot produce tap coordinates.

Click TAP TO NEXT promptly before the introduction auto-advances after 30 seconds. If it has already advanced, an observed battle can confirm the round.

Require two stable frames and a foreground check before every click. Wait without sending input on combat screens. Read the score, optional rank notice, experience and reward screens in order. Count each confirmed battle once at its reward screen. Stop there when the finite target is reached. Otherwise repeat only with a confirmed active button. Unknown transitions time out with a diagnostic screenshot. Never confirm refills, purchases, human verification or unknown dialogs. If a read loses the selected device or the game unexpectedly returns to stage selection, the GUI pauses for manual recovery. A failed input ends the run without replay.

## Profile schema

profile.json has `schema_version:1`, `reference_size:[1280,720]`, and `states` list. Each state has name, label, normalized `tap:[x,y]` or `tap:null`, and `templates` list. A template has name, `path` relative to profile_dir, normalized `search_roi:[left,top,right,bottom]`, threshold and optional `method` (`gray`, `edge`, `white_text`, `dialog_text` or `blue_icon`). Every anchor in at least one group must match and only one state may qualify. Normalize screenshots to reference size for matching, then map clicks back to original pixels. Source imagery is the game's content only, excluding the LDPlayer title and side toolbar. Template rectangles isolate fixed labels/buttons; backgrounds, unit art, score numbers and stage names are not identification features.

## UI

The Chinese Tkinter window displays ADB settings, device selection, a finite count or infinite mode, controls, status, loot and an event log. Persist settings in `settings.json`. Keep ADB and screenshot work off the Tk main thread. Launching `launch_ui(project_root: Path)` must leave the runner idle.
