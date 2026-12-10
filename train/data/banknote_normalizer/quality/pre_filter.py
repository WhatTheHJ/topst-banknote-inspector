"""[4] 1차 품질 필터 (변환 전): 블러(라플라시안 분산), 밝기, 클리핑, 크기, 잘림."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import cv2
import numpy as np

MEASURE_LONG_SIDE = 512  # 해상도가 달라도 블러 수치를 비교할 수 있게 박스를 이 크기로 맞춘 뒤 측정


@dataclass
class PreMetrics:
    blur_var: float
    brightness_mean: float
    clipped_ratio: float
    box_short_side: int


def measure(img: np.ndarray, box_xyxy: tuple[int, int, int, int]) -> PreMetrics:
    x0, y0, x1, y1 = box_xyxy
    roi = img[y0:y1, x0:x1]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    s = MEASURE_LONG_SIDE / max(gray.shape)
    g = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    blur = float(cv2.Laplacian(g, cv2.CV_64F).var())
    clipped = float(np.mean((gray <= 5) | (gray >= 250)))
    return PreMetrics(blur, float(gray.mean()), clipped, int(min(x1 - x0, y1 - y0)))


def check(m: PreMetrics, box_xyxy: tuple[int, int, int, int], img_shape: tuple[int, ...],
          cfg: dict[str, Any]) -> Optional[str]:
    """통과하면 None, 아니면 탈락 사유."""
    h, w = img_shape[:2]
    x0, y0, x1, y1 = box_xyxy
    b = cfg["border_margin_px"]
    if x0 <= b or y0 <= b or x1 >= w - b or y1 >= h - b:
        return "touches_border"
    if m.box_short_side < cfg["min_box_short_side_px"]:
        return "too_small"
    if m.blur_var < cfg["blur_min_var"]:
        return "blurry"
    if m.brightness_mean < cfg["brightness_min"]:
        return "too_dark"
    if m.brightness_mean > cfg["brightness_max"]:
        return "too_bright"
    if m.clipped_ratio > cfg["clipped_max_ratio"]:
        return "clipped"
    return None
