"""[5] 윤곽선 검출 + 꼭짓점 근사로 네 모퉁이를 얻고, 변마다 직선을 맞춰 모퉁이를 보정한다.

부산물로 테두리 직선성(평평함 지표)도 계산한다.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


TRIM = 0.15


@dataclass
class Quad:
    corners: np.ndarray      # (4, 2) float32, TL, TR, BR, BL (긴 변이 가로)
    straightness: float      # max(변별 직선 잔차 RMS, 상위 15% 제외) / 짧은 변 길이
    method: str              # approx | min_area_rect (+ "+refined")

    @property
    def edge_lengths(self) -> np.ndarray:
        c = self.corners
        return np.linalg.norm(np.roll(c, -1, axis=0) - c, axis=1)

    @property
    def aspect(self) -> float:
        e = self.edge_lengths
        return float((e[0] + e[2]) / (e[1] + e[3]))


def order_corners(pts: np.ndarray) -> np.ndarray:
    """화면 기준 시계 방향 정렬 후, 위쪽 긴 변의 왼쪽 끝을 첫 점(TL)으로 둔다."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]  # y축이 아래 방향이므로 오름차순 = 시계 방향
    e = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    long_edges = (0, 2) if e[0] + e[2] >= e[1] + e[3] else (1, 3)

    def mid(i: int) -> tuple[float, float]:
        m = (pts[i] + pts[(i + 1) % 4]) / 2
        return float(m[1]), float(m[0])

    start = min(long_edges, key=mid)
    return np.roll(pts, -start, axis=0)


def _approx_quad(contour: np.ndarray) -> tuple[np.ndarray, str]:
    hull = cv2.convexHull(contour)
    peri = cv2.arcLength(hull, True)
    for eps in np.linspace(0.01, 0.10, 19):
        ap = cv2.approxPolyDP(hull, eps * peri, True)
        if len(ap) == 4:
            return ap.reshape(4, 2).astype(np.float32), "approx"
        if len(ap) < 4:
            break
    return cv2.boxPoints(cv2.minAreaRect(contour)).astype(np.float32), "min_area_rect"


def _intersect(p1, d1, p2, d2) -> Optional[np.ndarray]:
    a = np.array([[d1[0], -d2[0]], [d1[1], -d2[1]]], np.float64)
    if abs(np.linalg.det(a)) < 1e-9:
        return None
    t = np.linalg.solve(a, np.asarray(p2, np.float64) - np.asarray(p1, np.float64))
    return np.asarray(p1) + t[0] * np.asarray(d1)


def _refine(quad: np.ndarray, pts: np.ndarray) -> tuple[np.ndarray, float, bool]:
    """변별 Huber 직선 피팅. (보정된 모퉁이, 직선성, 보정 성공 여부)."""
    e = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)
    short = float(min(e))
    lines, rms = [], []
    for i in range(4):
        a, b = quad[i].astype(np.float64), quad[(i + 1) % 4].astype(np.float64)
        d = b - a
        L = np.linalg.norm(d)
        u = d / L
        n = np.array([-u[1], u[0]])
        rel = pts - a
        t, dist = rel @ u, np.abs(rel @ n)
        sel = (t > 0.1 * L) & (t < 0.9 * L) & (dist < 0.08 * short)
        if sel.sum() < 10:
            return quad, float("nan"), False
        vx, vy, x0, y0 = cv2.fitLine(pts[sel].astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        nn = np.array([-vy, vx], np.float64)
        r = np.abs((pts[sel] - np.array([x0, y0])) @ nn)
        # 손가락 같은 국소 가림은 일부 구간만 튀므로 상위 TRIM 비율을 버리고 RMS를 잰다.
        # 접힘/휨은 변 전체가 휘어서 그대로 남는다.
        r = np.sort(r)[: max(10, int(len(r) * (1 - TRIM)))]
        rms.append(float(np.sqrt(np.mean(r ** 2))))
        lines.append(((x0, y0), (vx, vy)))
    straightness = max(rms) / short

    refined = []
    for i in range(4):
        p = _intersect(*lines[i - 1], *lines[i])  # 모퉁이 i = 변 i-1 과 변 i 의 교점
        if p is None:
            return quad, straightness, False
        refined.append(p)
    refined = np.asarray(refined, np.float32)
    diag = float(np.linalg.norm(quad[0] - quad[2]))
    if np.max(np.linalg.norm(refined - quad, axis=1)) > 0.05 * diag:
        return quad, straightness, False
    return refined, straightness, True


def find_quad(fg_mask: np.ndarray, offset: tuple[int, int] = (0, 0)) -> Optional[Quad]:
    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    if cv2.contourArea(c) < 100:
        return None
    quad, method = _approx_quad(c)
    quad = order_corners(quad)
    pts = c.reshape(-1, 2).astype(np.float64)
    quad, straight, ok = _refine(quad, pts)
    if ok:
        method += "+refined"
    quad = order_corners(quad) + np.asarray(offset, np.float32)
    return Quad(quad.astype(np.float32), straight, method)
