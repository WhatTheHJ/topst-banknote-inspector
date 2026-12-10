"""[5] 지폐 영역: 라벨 박스 주변을 여백과 함께 잘라내고 GrabCut으로 지폐 픽셀을 분할한다."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Crop:
    image: np.ndarray
    offset: tuple[int, int]                 # 원본 이미지에서 crop 좌상단 (x, y)
    box_in_crop: tuple[int, int, int, int]  # (x, y, w, h)


def crop_box(img: np.ndarray, box_xyxy: tuple[int, int, int, int], margin: float) -> Crop:
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box_xyxy
    mx, my = int((x1 - x0) * margin), int((y1 - y0) * margin)
    cx0, cy0 = max(0, x0 - mx), max(0, y0 - my)
    cx1, cy1 = min(w, x1 + mx), min(h, y1 + my)
    return Crop(img[cy0:cy1, cx0:cx1], (cx0, cy0), (x0 - cx0, y0 - cy0, x1 - x0, y1 - y0))


def segment(crop: Crop, work_size: int, iters: int) -> np.ndarray:
    """GrabCut 전경 마스크 (crop 크기, uint8 0/255). 가장 큰 연결 성분만 남기고 구멍을 메운다."""
    img = crop.image
    h, w = img.shape[:2]
    s = min(1.0, work_size / max(h, w))
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
    sh, sw = small.shape[:2]
    bx, by, bw, bh = (int(round(v * s)) for v in crop.box_in_crop)
    bx1, by1 = min(sw, bx + bw), min(sh, by + bh)

    mask = np.full((sh, sw), cv2.GC_BGD, np.uint8)
    mask[by:by1, bx:bx1] = cv2.GC_PR_FGD
    # 박스 중심부(±10%)는 기울어진 지폐라도 지폐 위에 있으므로 확정 전경
    cx, cy = (bx + bx1) // 2, (by + by1) // 2
    rx, ry = max(1, (bx1 - bx) // 10), max(1, (by1 - by) // 10)
    mask[cy - ry:cy + ry, cx - rx:cx + rx] = cv2.GC_FGD
    if not (mask == cv2.GC_BGD).any():
        # 배경 샘플이 없으면 GrabCut이 실패하므로 테두리 1px을 배경으로 둔다
        mask[0, :] = mask[-1, :] = mask[:, 0] = mask[:, -1] = cv2.GC_BGD

    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(small, mask, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

    k = max(3, (min(sh, sw) // 60) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if n <= 1:
        return np.zeros((h, w), np.uint8)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    fg = np.where(labels == largest, 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    fg = np.zeros_like(fg)
    cv2.drawContours(fg, contours, -1, 255, thickness=cv2.FILLED)

    if s < 1:
        fg = cv2.resize(fg, (w, h), interpolation=cv2.INTER_LINEAR)
        fg = np.where(fg >= 128, 255, 0).astype(np.uint8)
    return fg
