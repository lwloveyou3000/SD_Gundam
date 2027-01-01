"""Single-input stage workflow with conservative transitions and interruptible waits."""
from __future__ import annotations

from dataclasses import dataclass, field
from collections import deque
from datetime import datetime
import json
import math
from pathlib import Path
import threading
import time
from typing import Callable, TYPE_CHECKING

import cv2
import numpy as np

from .vision import Detection, NO_INPUT_STATES
from .adb import AdbDisconnectedError, AdbTimeoutError

if TYPE_CHECKING:
    from .loot import LootSnapshot


LABELS = {
    "prepare": "关卡准备", "sortie": "出击准备", "sortie_confirm": "空位编制出击确认",
    "sortie_terrain": "地形适性出击确认", "sortie_download": "关卡数据下载", "loading": "关卡加载中",
    "battle_intro": "战斗开始", "battle": "自动战斗中", "score": "分数结算",
    "rank_up": "玩家升级", "experience": "经验结算", "reward": "奖励结算",
    "reward_repeat": "再次出击", "reward_blocked": "再次出击不可用", "network_retry": "网络错误 100",
    "update_required": "游戏需要更新", "date_changed": "游戏跨日更新", "other_login": "其他设备登录",
    "device_offline": "模拟器已断开", "stage_returned": "已返回选关页",
}
INTERRUPTIONS = {
    "update_required": "游戏要求更新，请完成更新、登录并重新选关",
    "date_changed": "游戏已跨日，请返回标题并重新选关",
    "other_login": "账号已在其他设备登录，请确认账号状态并重新选关",
    "network_retry": "网络错误 100，请检查连接并手动处理提示",
    "reward_blocked": "再次出击不可用，请检查体力和关卡次数",
    "stage_returned": "战斗未结算就返回了选关页，请确认当前关卡",
    "battle": "战斗等待超时，画面仍在战斗中，请检查 AUTO 和游戏是否卡住",
}
LAUNCH_PROMPTS = {"sortie_confirm", "sortie_terrain", "sortie_download"}
REWARDS = {"reward", "reward_blocked"}
SETTLEMENT = {"score", "experience", "rank_up"} | REWARDS
START_PAGES = {"prepare", "sortie", "battle_intro", "battle"} | SETTLEMENT
NEXT = {"prepare": "sortie", "sortie": "battle_intro", "battle_intro": "score",
        "score": "experience", "experience": "reward", "reward": "battle_intro"}
SCREENSHOT_TIMEOUT_LIMIT = 3
RETRY_GRACE_SECONDS = 5.0


@dataclass
class _Flow:
    """Per-launch permissions and credit for a battle witnessed by this run."""
    expected: str | None = None
    battle_active: bool = False
    battle_seen: bool = False
    rank_seen: bool = False
    network_retried: bool = False
    pending_prompts: set[str] = field(default_factory=set)
    launch_wait: str | None = None

    def permits(self, state: str) -> bool:
        if self.expected is None:
            return state in START_PAGES
        if state in LAUNCH_PROMPTS:
            return self.expected == "battle_intro" and state in self.pending_prompts
        if state == "rank_up":
            return not self.rank_seen and self.expected in {"experience", "reward"}
        if state in REWARDS:
            # The rank screen can precede or replace the EXP screen.
            return self.expected in {"reward", "reward_repeat"} or (
                self.expected == "experience" and self.rank_seen)
        if state == "network_retry":
            return not self.network_retried
        return state == self.expected

    def enter_battle(self, *, seen: bool) -> None:
        self.battle_active = True
        self.battle_seen = seen
        self.pending_prompts.clear()
        self.launch_wait = None
        self.expected = "score"

    def after_tap(self, state: str) -> None:
        if state == "network_retry":
            # A retry resumes the pending operation. Never replay that operation.
            self.network_retried = True
            return
        self.network_retried = False
        if state in LAUNCH_PROMPTS:
            self.pending_prompts.remove(state)
            if state == "sortie_download":
                self.launch_wait = state
        elif state == "rank_up":
            self.rank_seen = True
            self.expected = self.expected or "experience"
        elif state == "battle_intro":
            self.enter_battle(seen=False)
        else:
            self.expected = NEXT[state]
            if state in {"sortie", "reward"}:
                self.pending_prompts = LAUNCH_PROMPTS.copy()
                self.rank_seen = self.battle_seen = False
                self.launch_wait = None


@dataclass(frozen=True)
class RunConfig:
    rounds: int = 1
    infinite: bool = False
    poll_interval: float = 0.25
    stable_frames: int = 2
    action_cooldown: float = 0.5
    transition_timeout: float = 60.0
    battle_timeout: float = 900.0
    diagnostics_dir: Path = Path("logs")
    foreground_interval: float = 5.0
    pause_on_interruption: bool = False

    def __post_init__(self):
        if isinstance(self.rounds, bool) or not isinstance(self.rounds, int) or self.rounds < 1:
            raise ValueError("目标次数必须是正整数")
        if isinstance(self.stable_frames, bool) or not isinstance(self.stable_frames, int) or self.stable_frames < 2:
            raise ValueError("至少需要连续两帧确认页面")
        for name in ("poll_interval", "transition_timeout", "battle_timeout", "foreground_interval"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} 必须大于 0")
        if not math.isfinite(self.action_cooldown) or self.action_cooldown < 0:
            raise ValueError("action_cooldown 不能是负数")


@dataclass(frozen=True)
class RunEvent:
    kind: str
    message: str = ""
    state: str = ""
    completed: int = 0
    frame: np.ndarray | None = None
    loot: LootSnapshot | None = None


class BotRunner:
    def __init__(self, adb, detector, config: RunConfig, on_event: Callable[[RunEvent], None], loot_reader=None):
        self.adb = adb
        self.detector = detector
        self.config = config
        self.on_event = on_event
        self.loot_reader = loot_reader
        self._condition = threading.Condition(threading.RLock())
        self._stop = threading.Event()
        self._pause = threading.Event()
        self._running = False
        self._thread: threading.Thread | None = None
        self.completed = 0
        self._state = ""
        self._last_frame: np.ndarray | None = None
        self._last_detection: Detection | None = None
        self._pending_events: deque[tuple[str, str]] = deque()
        self._foreground_checked_at = -math.inf
        self._foreground_timeouts = 0
        self._foreground_recovery_started: float | None = None
        self._foreground_recovery_elapsed = 0.0
        self._device_disconnected = False

    @property
    def running(self) -> bool:
        with self._condition:
            return self._running

    @property
    def paused(self) -> bool:
        return self._pause.is_set() and self.running

    def _event(self, kind: str, message: str = "", frame=None, loot=None) -> None:
        try:
            self.on_event(RunEvent(kind, message, self._state, self.completed, frame, loot))
        except Exception:
            # A closing GUI or observer failure must never leave a click loop alive.
            self._stop.set()
            raise

    def _claim(self) -> None:
        if self._running:
            raise RuntimeError("脚本已经在运行")
        self._stop.clear()
        self._pause.clear()
        self._running = True
        self.completed = 0
        self._state = ""
        self._last_frame = None
        self._last_detection = None
        self._pending_events.clear()
        self._foreground_checked_at = -math.inf
        self._foreground_timeouts = 0
        self._foreground_recovery_started = None
        self._foreground_recovery_elapsed = 0.0
        self._device_disconnected = False

    def start(self) -> None:
        with self._condition:
            self._claim()
            self._thread = threading.Thread(target=self._run_main, name="gget-stage-runner", daemon=True)
            self._thread.start()

    def run(self) -> None:
        with self._condition:
            self._claim()
            self._thread = threading.current_thread()
        self._run_main()

    def stop(self) -> None:
        # Set before taking the action lock so a queued tap sees cancellation.
        self._stop.set()
        with self._condition:
            self._condition.notify_all()

    def pause(self, message: str = "已暂停；恢复后重新确认页面") -> None:
        if not self._running or self._pause.is_set() or self._stop.is_set():
            return
        self._pause.set()
        with self._condition:
            self._pending_events.append(("paused", message))
            self._condition.notify_all()

    def resume(self) -> None:
        if not self.running or not self._pause.is_set() or self._stop.is_set():
            return
        with self._condition:
            self._pause.clear()
            self._pending_events.append(("resumed", "已恢复"))
            self._condition.notify_all()

    def join(self, timeout=None) -> None:
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)

    def _active(self) -> tuple[bool, float]:
        started = time.monotonic()
        waited = False
        with self._condition:
            while self._pending_events:
                self._event(*self._pending_events.popleft())
            while self._pause.is_set() and not self._stop.is_set():
                waited = True
                self._condition.wait()
                while self._pending_events:
                    self._event(*self._pending_events.popleft())
        return not self._stop.is_set(), time.monotonic() - started if waited else 0.0

    def _sleep(self) -> None:
        with self._condition:
            if not self._pause.is_set() and not self._stop.is_set():
                self._condition.wait(self.config.poll_interval)

    def _tap(self, detection: Detection) -> bool:
        if detection.state in NO_INPUT_STATES:
            raise RuntimeError(f"{LABELS[detection.state]}页面禁止点击")
        if detection.tap is None:
            raise RuntimeError("识别页面没有安全点击位置")
        # Recheck immediately before input, even if capture happened seconds ago.
        foreground = self._check_foreground(force=True)
        if foreground is None:
            return False
        if not foreground:
            raise RuntimeError("游戏不在前台，已停止点击")
        with self._condition:
            if self._stop.is_set() or self._pause.is_set():
                return False
            self.adb.tap(*detection.tap)
        return True

    def _pause_disconnected_read(self, error: AdbDisconnectedError) -> None:
        # Only read operations enter this path. A failed input still terminates
        # the run because we cannot tell whether the device processed it.
        if not self.config.pause_on_interruption:
            raise error
        self._device_disconnected = True
        self._state = "device_offline"
        self._foreground_checked_at = -math.inf
        self._foreground_timeouts = 0
        self._foreground_recovery_started = None
        self.pause(f"已暂停，请恢复原模拟器连接并将游戏切回前台，再点「继续」。{error}")

    def _check_foreground(self, *, force: bool = False) -> bool | None:
        if self._stop.is_set() or self._pause.is_set():
            return None
        if not force and not self._foreground_timeouts and time.monotonic() - self._foreground_checked_at < self.config.foreground_interval:
            return True
        query_started = time.monotonic()
        try:
            foreground = self.adb.is_game_foreground()
        except AdbDisconnectedError as exc:
            self._pause_disconnected_read(exc)
            return None
        except AdbTimeoutError as exc:
            self._foreground_checked_at = -math.inf
            if self._stop.is_set():
                return None
            if self._foreground_recovery_started is None:
                self._foreground_recovery_started = query_started
            if self._pause.is_set():
                return None
            self._foreground_timeouts += 1
            if self._foreground_timeouts >= 3:
                raise AdbTimeoutError(f"前台检查连续3次超时，已停止：{exc}") from exc
            self._event("log", f"前台检查超时（{self._foreground_timeouts}/3），重新确认页面后再操作")
            return None
        if self._stop.is_set():
            return None
        if self._pause.is_set():
            self._foreground_checked_at = -math.inf
            if self._foreground_recovery_started is None:
                self._foreground_recovery_started = query_started
            return None
        if self._foreground_recovery_started is not None:
            self._foreground_recovery_elapsed += time.monotonic() - self._foreground_recovery_started
            self._foreground_recovery_started = None
        self._foreground_timeouts = 0
        self._foreground_checked_at = time.monotonic() if foreground else -math.inf
        return foreground

    def _diagnostic(self, reason: str, *, capture_if_missing: bool = True) -> str:
        directory = Path(self.config.diagnostics_dir)
        directory.mkdir(parents=True, exist_ok=True)
        stem = datetime.now().strftime("error_%Y%m%d_%H%M%S_%f")
        frame = self._last_frame
        if frame is None and capture_if_missing:
            try:
                frame = self.adb.screenshot()
            except Exception:
                pass
        image_path = directory / f"{stem}.png"
        if frame is not None:
            success, encoded = cv2.imencode(".png", frame)
            if success:
                encoded.tofile(str(image_path))
        details = {"error": reason, "state": self._state, "completed": self.completed,
                   "detection": self._last_detection.details if self._last_detection else None,
                   "screenshot": image_path.name if image_path.exists() else None}
        report_path = directory / f"{stem}.json"
        report_path.write_text(json.dumps(details, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        return str(image_path if image_path.exists() else report_path)

    def _record_reward(self, frame: np.ndarray) -> None:
        self.completed += 1
        if self.loot_reader is not None:
            try:
                loot = self.loot_reader.read(frame)
            except Exception as loot_error:
                from .loot import LootSnapshot
                loot = LootSnapshot(warnings=(f"本轮战利品识别失败：{loot_error}",))
            if not loot.drops and not loot.warnings:
                from .loot import LootSnapshot
                loot = LootSnapshot(warnings=("本轮未能读取战利品，数量待确认",))
            self._event("loot", loot=loot)
            for warning in loot.warnings:
                self._event("log", warning)
        self._event("progress", f"已完成 {self.completed} 次")

    def _run_main(self) -> None:
        flow = _Flow()
        resume_settlement = False
        phase_started = time.monotonic()
        last_action = -math.inf
        stable_state = None
        stable_count = 0
        screenshot_timeouts = 0
        result_message = "已停止"
        try:
            self._event("log", "开始识别关卡；请确保游戏已开启 AUTO")
            while not self._stop.is_set():
                active, pause_duration = self._active()
                if not active:
                    break
                if self._device_disconnected:
                    self._device_disconnected = False
                    resume_settlement = flow.battle_active or resume_settlement
                    flow = _Flow()
                    stable_state, stable_count = None, 0
                    screenshot_timeouts = 0
                    phase_started = time.monotonic() - pause_duration
                if pause_duration:
                    phase_started += pause_duration
                    last_action += pause_duration
                    stable_state, stable_count = None, 0
                    self._foreground_checked_at = -math.inf
                    if self._foreground_recovery_started is not None:
                        self._foreground_recovery_started += pause_duration
                foreground = self._check_foreground()
                phase_started += self._foreground_recovery_elapsed
                self._foreground_recovery_elapsed = 0.0
                if foreground is None:
                    stable_state, stable_count = None, 0
                    self._sleep()
                    continue
                if not foreground:
                    raise RuntimeError("游戏不在前台，请返回游戏后重新启动")
                capture_started = time.monotonic()
                try:
                    frame = self.adb.screenshot()
                except AdbDisconnectedError as exc:
                    self._pause_disconnected_read(exc)
                    continue
                except AdbTimeoutError as exc:
                    if self._stop.is_set():
                        break
                    # Capture is read-only. Preserve the round and the expected
                    # page, but require fresh frames and a fresh focus check.
                    phase_started += time.monotonic() - capture_started
                    stable_state, stable_count = None, 0
                    self._foreground_checked_at = -math.inf
                    screenshot_timeouts += 1
                    if screenshot_timeouts >= SCREENSHOT_TIMEOUT_LIMIT:
                        raise AdbTimeoutError(f"截图连续{SCREENSHOT_TIMEOUT_LIMIT}次超时，已停止：{exc}") from exc
                    self._event("log", f"截图超时（{screenshot_timeouts}/{SCREENSHOT_TIMEOUT_LIMIT}），将重试并重新确认页面")
                    self._sleep()
                    continue
                if screenshot_timeouts:
                    screenshot_timeouts = 0
                    self._event("log", "截图恢复，继续当前轮次")
                self._last_frame = frame
                self._event("frame", frame=frame)
                if self._stop.is_set() or self._pause.is_set():
                    stable_state, stable_count = None, 0
                    continue
                detection = self.detector.detect(frame)
                self._last_detection = detection
                state = detection.state
                if state != stable_state or state is None:
                    stable_state, stable_count = state, 1 if state is not None else 0
                else:
                    stable_count += 1
                now = time.monotonic()
                ready = state is not None and stable_count >= self.config.stable_frames
                if ready and resume_settlement and state in START_PAGES:
                    # AUTO can finish while a user is handling a stalled battle
                    # or a connection prompt. Only carry credit into settlement,
                    # never into a new launch or a different login.
                    flow.battle_active = state in SETTLEMENT
                    resume_settlement = False
                if ready and state == "loading" and flow.expected == "battle_intro" and not flow.launch_wait:
                    # A confirmed loading screen can take longer than a normal transition.
                    # Do not extend the deadline on each frame or infer a battle from it.
                    flow.launch_wait = state
                    self._state = state
                    self._event("state", "已识别关卡加载画面，等待战斗开始")
                if ready and state == "battle" and flow.expected in {None, "battle_intro", "score"}:
                    if not flow.battle_seen:
                        self._state = state
                        self._event("state", "已确认：自动战斗中（等待结算，不发送输入）")
                        if self._stop.is_set() or self._pause.is_set():
                            stable_state, stable_count = None, 0
                            continue
                        flow.enter_battle(seen=True)
                        phase_started = now
                        self._event("log", "已识别战斗标志，等待分数结算")
                    elif self._state == "network_retry":
                        self._state = state
                        self._event("state", "已恢复自动战斗，等待分数结算")

                # Interruptions have priority over the underlying page. A retry
                # dialog may linger briefly while the server processes the tap.
                interruption = None
                if ready and state == "prepare" and flow.battle_active:
                    interruption = "stage_returned"
                elif ready and state in INTERRUPTIONS and state not in {"reward_blocked", "battle"}:
                    if state != "network_retry" or flow.expected is None:
                        interruption = state
                    elif flow.network_retried and now - last_action >= RETRY_GRACE_SECONDS:
                        interruption = state
                elif ready and flow.expected is None and state not in START_PAGES and state != "loading":
                    raise RuntimeError("请停在已选关卡、出击准备、战斗开始、自动战斗或结算页面后启动")

                if (ready and not interruption and state != "battle" and flow.permits(state)
                        and now - last_action >= self.config.action_cooldown):
                    self._state = state
                    self._event("state", f"已确认：{LABELS.get(state, state)}")
                    if self._stop.is_set() or self._pause.is_set():
                        stable_state, stable_count = None, 0
                        continue
                    if flow.expected is None and state in SETTLEMENT and not flow.battle_active:
                        self._event("log", "接续已打开的结算页，本页奖励不计入本次统计，从下一战开始计数")
                    if state in REWARDS:
                        # Move past the credit boundary before any callback or tap.
                        # Re-observing the same reward can only retry the action.
                        flow.expected = "reward_repeat"
                        if flow.battle_active:
                            flow.battle_active = False
                            self._record_reward(frame)
                            if not self.config.infinite and self.completed >= self.config.rounds:
                                result_message = f"已完成目标 {self.completed} 次，停在奖励页面"
                                break
                        if self._stop.is_set() or self._pause.is_set():
                            stable_state, stable_count = None, 0
                            continue
                        if state == "reward_blocked":
                            interruption = state
                    if not interruption:
                        if not self._tap(detection):
                            stable_state, stable_count = None, 0
                            self._sleep()
                            continue
                        self._event("log", f"已点击：{LABELS.get(state, state)}")
                        last_action = phase_started = time.monotonic()
                        flow.after_tap(state)
                        stable_state, stable_count = None, 0

                if (self.config.pause_on_interruption and ready and state == "battle"
                        and flow.expected == "score" and now - phase_started > self.config.battle_timeout):
                    interruption = state
                if interruption:
                    self._state = interruption
                    reason = INTERRUPTIONS[interruption]
                    if not self.config.pause_on_interruption:
                        self._event("interrupted", reason)
                        result_message = f"已停止，完成 {self.completed} 次"
                        break
                    self.pause(f"已暂停，{reason}。处理后点「继续」，已完成的轮数和战利品会保留")
                    # Manual recovery may return to a different stage or to the
                    # original reward. Discard pending inputs, never earned totals.
                    resume_settlement = (flow.battle_active or resume_settlement) and interruption in {"battle", "network_retry"}
                    flow = _Flow()
                    stable_state, stable_count = None, 0
                    self._foreground_checked_at = -math.inf
                    phase_started = time.monotonic()
                    continue

                # An intro that never went away is a failed transition. A
                # confirmed battle and its unrecognized animations get the
                # longer watchdog without resetting it on every combat frame.
                waiting_for_battle = flow.expected == "score" and state not in {"prepare", "sortie", "battle_intro"}
                waiting_for_launch = flow.launch_wait and flow.expected == "battle_intro"
                timeout = self.config.battle_timeout if waiting_for_battle or waiting_for_launch else self.config.transition_timeout
                if time.monotonic() - phase_started > timeout:
                    if waiting_for_launch:
                        if flow.launch_wait == "loading":
                            raise RuntimeError("关卡加载超时，请检查游戏连接和加载进度")
                        raise RuntimeError("等待关卡数据下载后进入战斗超时；请检查下载进度或游戏提示")
                    if waiting_for_battle:
                        raise RuntimeError("等待战斗结算超时；请检查 AUTO、体力或游戏提示")
                    if flow.expected == "score":
                        raise RuntimeError("战斗开始页面未正常切换；请检查游戏提示后人工处理")
                    target = LABELS.get(flow.expected, flow.expected) if flow.expected else "可启动的关卡页面"
                    raise RuntimeError(f"等待{target}超时；遇到未知页面或弹窗，请人工处理")
                self._sleep()
        except Exception as exc:
            if not self._stop.is_set():
                result_message = "发生错误，已停止"
                try:
                    path = self._diagnostic(str(exc), capture_if_missing=screenshot_timeouts == 0)
                    self._event("error", f"{exc}；诊断截图：{path}")
                except Exception as diagnostic_error:
                    try:
                        self._event("error", f"{exc}；诊断保存失败：{diagnostic_error}")
                    except Exception:
                        pass
        finally:
            with self._condition:
                self._running = False
                self._pause.clear()
                self._condition.notify_all()
            try:
                self._event("finished", result_message)
            except Exception:
                pass
