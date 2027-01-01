"""Conservative fixed-anchor matching, independent of stage and unit artwork."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path

import cv2
import numpy as np


NO_INPUT_STATES = frozenset({"battle", "update_required", "reward_blocked", "date_changed", "other_login", "loading"})


@dataclass(frozen=True)
class Detection:
    state: str | None
    confidence: float
    tap: tuple[int, int] | None
    details: dict = field(default_factory=dict)


@dataclass(frozen=True)
class _Anchor:
    name: str
    roi: tuple[float, float, float, float]
    threshold: float
    method: str
    allow_pulse: bool
    variants: tuple[tuple[float, np.ndarray, np.ndarray], ...]
    group: int = 0
    foreground_only: bool = False
    pulse_details: tuple[np.ndarray, ...] = ()


def _gray(frame: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def _edge(gray: np.ndarray) -> np.ndarray:
    return cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 50, 140)


def _text_detail(gray: np.ndarray) -> np.ndarray:
    """Remove gradual brightness changes behind a fixed text prompt."""
    return cv2.subtract(gray, cv2.GaussianBlur(gray, (0, 0), 2.5), dtype=cv2.CV_32F)


def _white_text(frame: np.ndarray) -> np.ndarray:
    """Keep bright, nearly neutral title strokes instead of their stage backdrop."""
    blue, green, red = cv2.split(frame)
    darkest = cv2.min(cv2.min(blue, green), red)
    brightest = cv2.max(cv2.max(blue, green), red)
    brightness = np.clip((darkest.astype(np.float32) - 180.0) / 50.0, 0.0, 1.0)
    channel_range = cv2.subtract(brightest, darkest).astype(np.float32)
    neutrality = np.clip((35.0 - channel_range) / 20.0, 0.0, 1.0)
    return (brightness * neutrality * 255.0).astype(np.uint8)


def _blue_icon(frame: np.ndarray) -> np.ndarray:
    """Keep the loading ring's blue strokes without its stage artwork."""
    blue, green, red = (channel.astype(np.float32) for channel in cv2.split(frame))
    blueness = np.clip((blue - np.maximum(green, red) - 15.0) / 55.0, 0.0, 1.0)
    brightness = np.clip((blue - 80.0) / 100.0, 0.0, 1.0)
    return (blueness * brightness * 255.0).astype(np.uint8)


def _retry_digits_match(patch: np.ndarray, template: np.ndarray) -> bool:
    # The shared "错误代码" prefix dominates whole-line correlation. Verify
    # each glyph of "100" separately at its position in network_retry_code.png.
    height, width = template.shape
    for left in (118, 133, 148):
        columns = slice(round(width * left / 169), round(width * (left + 15) / 169))
        rows = slice(round(height * 4 / 34), round(height * 30 / 34))
        score = cv2.matchTemplate(patch[rows, columns], template[rows, columns], cv2.TM_CCOEFF_NORMED)[0, 0]
        if not math.isfinite(score) or score < .94:
            return False
    return True


class ScreenDetector:
    def __init__(self, profile_dir: str | Path):
        self.profile_dir = Path(profile_dir).resolve()
        profile = json.loads((self.profile_dir / "profile.json").read_text(encoding="utf-8-sig"))
        if profile.get("schema_version") != 1:
            raise ValueError("不支持的识别配置版本")
        size = profile.get("reference_size", [])
        if len(size) != 2 or any(not isinstance(v, int) or v < 1 for v in size):
            raise ValueError("reference_size 必须包含两个正整数")
        self.reference_size = tuple(size)
        self.states: list[dict] = []
        seen = set()
        for item in profile.get("states", []):
            name = item["name"]
            if not isinstance(name, str) or not name or name in seen:
                raise ValueError("页面名称无效或重复")
            seen.add(name)
            raw_tap = item["tap"]
            if raw_tap is None:
                if name not in NO_INPUT_STATES:
                    raise ValueError(f"只有 battle、update_required、reward_blocked、date_changed、other_login、loading 页面可以没有点击位置：{name}")
                tap = None
            else:
                tap = tuple(raw_tap)
                if len(tap) != 2 or any(not math.isfinite(v) or not 0 <= v <= 1 for v in tap):
                    raise ValueError(f"{name} 的点击位置无效")
            # Observation/stop states never grant an input coordinate, even if
            # an edited profile accidentally contains one.
            if name in NO_INPUT_STATES:
                tap = None
            anchors = []
            alternatives = item.get("alternative_templates", [])
            if not isinstance(alternatives, list) or any(not isinstance(group, list) or len(group) < 3 for group in alternatives):
                raise ValueError("备用战斗标志必须是至少三个模板组成的列表")
            if alternatives and name != "battle":
                raise ValueError("备用模板组只允许用于无点击操作的 battle 页面")
            groups = [item.get("templates", []), *alternatives]
            if any(not group for group in groups):
                raise ValueError(f"页面 {name} 的模板组不能为空")
            for index, group in enumerate(groups[1:], 1):
                if not any(template.get("name") == "auto" for template in group):
                    raise ValueError("备用战斗模板组必须包含 auto 标志")
                names = [template.get("name", Path(template["path"]).stem) for template in group]
                paths = [str((self.profile_dir / template["path"]).resolve()) for template in group]
                if len(set(names)) != len(names) or len(set(paths)) != len(paths):
                    raise ValueError("备用战斗模板组必须包含相互独立的标志")
            for group_index, template in ((index, template) for index, group in enumerate(groups) for template in group):
                anchor_name = template.get("name", Path(template["path"]).stem)
                allow_pulse = template.get("allow_pulse", False)
                if not isinstance(allow_pulse, bool):
                    raise ValueError("allow_pulse 必须是布尔值")
                if allow_pulse and (name not in {"battle_intro", "rank_up"} or anchor_name not in {"button", "action"}):
                    raise ValueError("allow_pulse 只允许用于 battle_intro/rank_up 的 button/action 文字模板")
                path = (self.profile_dir / template["path"]).resolve()
                if not path.is_relative_to(self.profile_dir):
                    raise ValueError("模板必须位于配置目录内")
                loaded = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
                if loaded is None:
                    raise ValueError(f"无法读取模板：{path}")
                method = template.get("method", "gray")
                if method not in {"gray", "edge", "white_text", "dialog_text", "blue_icon"}:
                    raise ValueError(f"不支持的匹配方法：{method}")
                known_dialog_body = name in {"sortie_confirm", "sortie_download", "sortie_terrain"} and anchor_name == "body"
                known_stop_text = name in {"update_required", "date_changed", "other_login"} and anchor_name in {"header", "body", "button"}
                known_retry_text = name == "network_retry" and anchor_name in {"header", "body", "code", "back"}
                if method == "dialog_text" and not (known_dialog_body or known_stop_text or known_retry_text):
                    raise ValueError("dialog_text 只允许用于已知弹窗的固定文字")
                if method == "white_text" and (name not in {"prepare", "sortie"} or anchor_name != "header"):
                    raise ValueError("white_text 只允许用于 prepare/sortie 的 header 文字模板")
                if method == "blue_icon" and (name != "loading" or anchor_name != "spinner"):
                    raise ValueError("blue_icon 只允许用于 loading 的 spinner 标志")
                foreground_only = template.get("foreground_only", False)
                if not isinstance(foreground_only, bool):
                    raise ValueError("foreground_only 必须是布尔值")
                if foreground_only and (name not in {"battle_intro", "rank_up", "loading"} or anchor_name != "header" or method != "gray" or allow_pulse):
                    raise ValueError("foreground_only 只允许用于 battle_intro/rank_up/loading 的严格灰度 header")
                roi = tuple(template["search_roi"])
                if (len(roi) != 4 or any(not math.isfinite(v) or not 0 <= v <= 1 for v in roi)
                        or roi[0] >= roi[2] or roi[1] >= roi[3]):
                    raise ValueError(f"{name} 的搜索区域无效")
                threshold = float(template.get("threshold", 0.85))
                if not math.isfinite(threshold) or not 0 < threshold <= 1:
                    raise ValueError("匹配阈值必须介于 0 和 1 之间")
                if method == "white_text" and threshold < 0.88:
                    raise ValueError("white_text 的字形和前景亮度阈值不得低于 0.88")
                if method == "blue_icon" and threshold < 0.88:
                    raise ValueError("blue_icon 的字形和前景亮度阈值不得低于 0.88")
                if foreground_only and threshold < 0.90:
                    raise ValueError("foreground_only 字形阈值不得低于0.90")
                variants = []
                for scale in (0.90, 0.95, 1.0, 1.05, 1.10):
                    width = max(2, round(loaded.shape[1] * scale))
                    height = max(2, round(loaded.shape[0] * scale))
                    resized = cv2.resize(loaded, (width, height), interpolation=cv2.INTER_LINEAR)
                    pixels = _gray(resized)
                    gray_pixels = pixels
                    if foreground_only and np.count_nonzero(gray_pixels >= 200) < 20:
                        raise ValueError(f"模板没有足够的亮文字核心：{path.name}")
                    if method == "edge":
                        pixels = _edge(pixels)
                        # Ignore the crop perimeter: Canny there sees different
                        # neighbours than the same text in a complete screenshot.
                        if min(pixels.shape) <= 5:
                            raise ValueError(f"边缘模板太小：{path.name}")
                        pixels = pixels[2:-2, 2:-2]
                        gray_pixels = gray_pixels[2:-2, 2:-2]
                    elif method == "white_text":
                        pixels = _white_text(resized)
                        if np.count_nonzero(pixels >= 230) < 20:
                            raise ValueError(f"模板没有足够的白色文字前景：{path.name}")
                    elif method == "blue_icon":
                        pixels = _blue_icon(resized)
                        if np.count_nonzero(pixels >= 180) < 20:
                            raise ValueError(f"模板没有足够的蓝色图标前景：{path.name}")
                    elif method == "dialog_text":
                        # Normalize fine text rendered at different resolutions.
                        # The original background luminance still has to match.
                        pixels = gray_pixels = cv2.GaussianBlur(gray_pixels, (7, 7), 0)
                    # Constant templates produce misleading perfect normalized matches.
                    if float(pixels.std()) < 1.0:
                        raise ValueError(f"模板没有足够的文字/边缘特征：{path.name}")
                    variants.append((scale, pixels, gray_pixels))
                pulse_details = tuple(_text_detail(pixels) for _, pixels, _ in variants) if allow_pulse and method == "gray" else ()
                anchors.append(_Anchor(anchor_name, roi, threshold, method, allow_pulse, tuple(variants),
                                       group_index, foreground_only, pulse_details))
            if not anchors:
                raise ValueError(f"页面 {name} 至少需要一个模板")
            if any(anchor.allow_pulse for anchor in anchors):
                if sum(anchor.allow_pulse for anchor in anchors) != 1 or not any(not anchor.allow_pulse for anchor in anchors):
                    raise ValueError("脉冲文字只能设置一项，并且必须包含严格检查外观的其他页面标志")
            if any(anchor.method == "white_text" for anchor in anchors):
                if not any(anchor.name == "button" and anchor.method in {"gray", "edge"}
                           and not anchor.allow_pulse for anchor in anchors):
                    raise ValueError("white_text 标题必须包含严格检查外观的 button 模板")
            if any(anchor.foreground_only for anchor in anchors):
                companion_names = {"spinner"} if name == "loading" else {"button", "action"}
                if sum(anchor.foreground_only for anchor in anchors) != 1 or not any(
                        anchor.name in companion_names and anchor.method in {"gray", "edge", "blue_icon"} for anchor in anchors):
                    raise ValueError("foreground_only 标志必须单独设置，并伴随TAP字形或载入图标验证")
            self.states.append({"name": name, "label": item.get("label", name), "tap": tap, "anchors": anchors})
        if not self.states:
            raise ValueError("配置没有任何页面模板")

    def detect(self, bgr_frame: np.ndarray) -> Detection:
        if not isinstance(bgr_frame, np.ndarray) or bgr_frame.ndim != 3 or bgr_frame.shape[2] != 3 or not bgr_frame.size:
            raise ValueError("识别需要非空的 BGR 截图")
        height, width = bgr_frame.shape[:2]
        ref_width, ref_height = self.reference_size
        if abs((width / height) / (ref_width / ref_height) - 1.0) > 0.03:
            return Detection(None, 0.0, None, {"reason": "截图宽高比与识别配置不符", "size": [width, height]})
        normalized = bgr_frame if (width, height) == self.reference_size else cv2.resize(
            bgr_frame, self.reference_size, interpolation=cv2.INTER_AREA if width > ref_width else cv2.INTER_LINEAR)
        gray = _gray(normalized)
        edges = None
        title_regions = {}
        icon_regions = {}
        matches = []
        candidates = []
        for state in self.states:
            group_scores = {}
            group_passes = {}
            anchor_details = []
            for anchor in state["anchors"]:
                # Failing a required anchor rules out its group. Other groups
                # and other pages still run, so ambiguity always blocks taps.
                if group_passes.get(anchor.group) is False:
                    continue
                if anchor.method == "edge" and edges is None:
                    edges = _edge(gray)
                left, top, right, bottom = anchor.roi
                x1, y1 = math.floor(left * ref_width), math.floor(top * ref_height)
                x2, y2 = math.ceil(right * ref_width), math.ceil(bottom * ref_height)
                gray_area = gray[y1:y2, x1:x2]
                if anchor.method == "white_text":
                    if anchor.roi not in title_regions:
                        title_regions[anchor.roi] = _white_text(normalized[y1:y2, x1:x2])
                    area = title_regions[anchor.roi]
                elif anchor.method == "blue_icon":
                    if anchor.roi not in icon_regions:
                        icon_regions[anchor.roi] = _blue_icon(normalized[y1:y2, x1:x2])
                    area = icon_regions[anchor.roi]
                elif anchor.method == "edge":
                    area = edges[y1:y2, x1:x2]
                elif anchor.method == "dialog_text":
                    area = gray_area = cv2.GaussianBlur(gray_area, (7, 7), 0)
                else:
                    area = gray_area
                best, location, matched_scale = 0.0, None, None
                best_metrics = {"correlation": 0.0, "contrast": 0.0, "luminance": 0.0,
                                "contrast_ratio": 0.0, "mean_delta": 0.0, "visibility_ok": False}
                raw_best = None
                raw_best_correlation = -math.inf
                for scale, template, gray_template in anchor.variants:
                    th, tw = template.shape[:2]
                    if area.shape[0] < th or area.shape[1] < tw:
                        continue
                    result = cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED)
                    _, correlation, _, position = cv2.minMaxLoc(result)
                    px, py = position
                    gray_patch = gray_area[py:py + th, px:px + tw]
                    # Correlation alone also matches an anchor behind a dimmed
                    # modal. Keep its luminance and contrast consistent too.
                    ratio = float(gray_patch.std()) / max(float(gray_template.std()), 1.0)
                    contrast = min(ratio, 1.0 / ratio) if ratio > 0 else 0.0
                    mean_delta = float(gray_patch.mean()) - float(gray_template.mean())
                    luminance = max(0.0, 1.0 - abs(mean_delta) / 128.0)
                    contrast_ceiling = 2.2 if anchor.allow_pulse else 1.8
                    visibility_ok = 0.4 <= ratio <= contrast_ceiling and luminance >= 0.5
                    foreground_luminance = None
                    absolute_luminance = None
                    if anchor.foreground_only:
                        foreground = gray_template >= 200
                        foreground_ratio = float(gray_patch[foreground].mean()) / max(float(gray_template[foreground].mean()), 1.0)
                        foreground_luminance = min(foreground_ratio, 1.0 / foreground_ratio) if foreground_ratio > 0 else 0.0
                        foreground_floor = anchor.threshold if state["name"] in {"rank_up", "loading"} else .85
                        visibility_ok = math.isfinite(foreground_luminance) and foreground_luminance >= foreground_floor
                        score = correlation if visibility_ok else 0.0
                    elif anchor.method in {"white_text", "blue_icon"}:
                        # The anchor backdrop belongs to the stage. Check only
                        # bright stroke cores for unchanged foreground opacity;
                        # normalized shape alone could accept a dimmed modal.
                        foreground = template >= (230 if anchor.method == "white_text" else 180)
                        foreground_ratio = float(gray_patch[foreground].mean()) / max(
                            float(gray_template[foreground].mean()), 1.0)
                        foreground_luminance = min(foreground_ratio, 1.0 / foreground_ratio) if foreground_ratio > 0 else 0.0
                        visibility_ok = foreground_luminance >= anchor.threshold
                        score = min(correlation, foreground_luminance)
                    elif anchor.allow_pulse:
                        # The TAP label pulses independently of its fixed
                        # title/header. Retain text-shape matching and a visible
                        # contrast floor; every companion anchor remains strict.
                        score = correlation if visibility_ok else 0.0
                    else:
                        score = min(correlation, contrast, luminance)
                        if (state["name"] == "network_retry" and anchor.name == "code"
                                and score >= anchor.threshold and not _retry_digits_match(gray_patch, gray_template)):
                            score = 0.0
                        if state["name"] == "reward_blocked":
                            # Its disabled repeat label is already dark. An
                            # additional modal dim must not be mistaken for the
                            # same disabled control at a nearby template scale.
                            brightness_ratio = float(gray_patch.mean()) / max(float(gray_template.mean()), 1.0)
                            absolute_luminance = min(brightness_ratio, 1.0 / brightness_ratio) if brightness_ratio > 0 else 0.0
                            score = min(score, absolute_luminance)
                    metrics = {"correlation": round(float(correlation), 4), "contrast": round(contrast, 4),
                               "luminance": round(luminance, 4), "contrast_ratio": round(ratio, 4),
                               "mean_delta": round(mean_delta, 4), "visibility_ok": visibility_ok}
                    if foreground_luminance is not None:
                        metrics["foreground_luminance"] = round(foreground_luminance, 4)
                    if absolute_luminance is not None:
                        metrics["absolute_luminance"] = round(absolute_luminance, 4)
                    if math.isfinite(correlation) and correlation > raw_best_correlation:
                        raw_best_correlation = correlation
                        raw_best = {**metrics, "score": round(float(score), 4), "scale": scale,
                                    "location": [x1 + position[0], y1 + position[1]]}
                    if math.isfinite(score) and score > best:
                        best = float(score)
                        location = [x1 + position[0], y1 + position[1]]
                        matched_scale = scale
                        best_metrics = metrics
                if best < anchor.threshold and anchor.pulse_details:
                    # The regular match keeps its existing behavior. Only TAP
                    # can use a second, stricter shape match without the backdrop.
                    detailed = _text_detail(gray_area)
                    for (scale, _, _), template in zip(anchor.variants, anchor.pulse_details):
                        th, tw = template.shape
                        if detailed.shape[0] < th or detailed.shape[1] < tw:
                            continue
                        _, correlation, _, (px, py) = cv2.minMaxLoc(
                            cv2.matchTemplate(detailed, template, cv2.TM_CCOEFF_NORMED))
                        if not math.isfinite(correlation) or correlation < max(.86, anchor.threshold, best):
                            continue
                        detail_patch = detailed[py:py + th, px:px + tw]
                        contrast_ratio = float(detail_patch.std()) / max(float(template.std()), 1.0)
                        if not .4 <= contrast_ratio <= 3.0:
                            continue
                        best = correlation
                        location = [x1 + px, y1 + py]
                        matched_scale = scale
                        best_metrics = {"correlation": round(correlation, 4), "contrast_ratio": round(contrast_ratio, 4),
                                        "visibility_ok": True, "detail_match": True}
                group_scores.setdefault(anchor.group, []).append(best)
                group_passes[anchor.group] = group_passes.get(anchor.group, True) and best >= anchor.threshold
                anchor_details.append({"name": anchor.name, "score": round(best, 4), "threshold": anchor.threshold,
                                       "location": location, "scale": matched_scale, "method": anchor.method,
                                       "allow_pulse": anchor.allow_pulse, "group": anchor.group,
                                       "foreground_only": anchor.foreground_only,
                                       **best_metrics, "raw_best": raw_best})
            confidence = max(min(scores) for scores in group_scores.values())
            anchors_pass = any(group_passes.values())
            details = {"state": state["name"], "confidence": confidence, "matched": anchors_pass, "anchors": anchor_details}
            if len(group_scores) > 1:
                details["groups"] = [{"group": group, "confidence": min(scores), "matched": group_passes[group]}
                                     for group, scores in group_scores.items()]
            matches.append(details)
            if anchors_pass:
                candidates.append((state, confidence))
        details = {"size": [width, height], "matches": matches}
        if len(candidates) != 1:
            details["reason"] = "多个页面同时匹配，等待人工处理" if candidates else "没有页面的全部模板匹配"
            return Detection(None, max((m["confidence"] for m in matches), default=0.0), None, details)
        state, confidence = candidates[0]
        tap = None if state["tap"] is None else (
            min(width - 1, round(state["tap"][0] * width)), min(height - 1, round(state["tap"][1] * height)))
        details["label"] = state["label"]
        return Detection(state["name"], confidence, tap, details)
