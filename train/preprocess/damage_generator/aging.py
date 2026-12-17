"""노화 효과: 변색, 물 얼룩, 곰팡이 점, 구김 음영, 가장자리 갈변. 면적은 바꾸지 않는다.

부패(decay) 손상의 질감으로 쓰고, 손상 없는 지폐(오인 유발, 면적 100%)나
다른 손상 지폐에도 약하게 입힌다. strength 0~1 로 세기를 조절한다.
"""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .noise import fbm2d


def _u(rng, lohi) -> float:
    return float(rng.uniform(*lohi))


def dist_to_edge(removed: np.ndarray) -> np.ndarray:
    """남은 픽셀에서 '지폐 밖'(제거 영역 또는 템플릿 가장자리)까지 거리 (px)."""
    keep = np.pad(np.where(removed, 0, 255).astype(np.uint8), 1, constant_values=0)
    return cv2.distanceTransform(keep, cv2.DIST_L2, 5)[1:-1, 1:-1]


def _discolor(out, rng, s, cfg):
    h, w = out.shape[:2]
    gray = out.mean(axis=2, keepdims=True)
    desat = _u(rng, cfg["desat"]) * s
    out = out * (1 - desat) + gray * desat
    tints = np.float32([[0.78, 0.90, 0.95], [0.72, 0.84, 0.95], [0.85, 0.92, 0.88]])  # BGR: 누런/갈색/회녹색
    tint = tints[int(rng.integers(len(tints)))]
    out = out * (1 - s + s * tint)
    k = _u(rng, cfg["contrast_loss"]) * s
    mean = out.mean(axis=(0, 1), keepdims=True)
    out = (out - mean) * (1 - k) + mean
    grime = np.clip(fbm2d(h, w, rng, base_cells=5, octaves=4) * 1.5 + 0.2, 0, 1)
    return out * (1 - _u(rng, cfg["grime"]) * s * grime)[..., None]


def _stains(out, rng, s, cfg, d_edge):
    h, w = out.shape[:2]
    n = int(rng.integers(cfg["stains"][0], cfg["stains"][1] + 1))
    for _ in range(n):
        f = fbm2d(h, w, rng, base_cells=rng.uniform(2.5, 6), octaves=4)
        if rng.random() < 0.6:                                   # 가장자리에서 스며든 얼룩
            f = f + 0.6 * np.exp(-d_edge / rng.uniform(20, 60)) - 0.2
        mask = (f > rng.uniform(0.15, 0.35)).astype(np.float32)
        if mask.mean() < 0.002:
            continue
        soft = cv2.GaussianBlur(mask, (0, 0), 2.0)
        edge = cv2.GaussianBlur(cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)), (0, 0), 1.2)
        tint = np.float32([0.78, 0.86, 0.94])
        a = rng.uniform(0.4, 0.9) * s
        out = out * (1 - a * soft[..., None] * (1 - tint))
        out = out * (1 - a * 0.35 * np.clip(edge * 2, 0, 1))[..., None]   # 물자국 테두리
    return out


def _crumple(out, rng, s, cfg):
    h, w = out.shape[:2]
    ridged = 1.0 - np.abs(fbm2d(h, w, rng, base_cells=rng.uniform(5, 12), octaves=4))
    gx = cv2.Sobel(ridged, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(ridged, cv2.CV_32F, 0, 1, ksize=3)
    a = rng.uniform(0, 2 * np.pi)
    shade = gx * np.cos(a) + gy * np.sin(a)
    shade /= max(float(np.abs(shade).max()), 1e-6)
    return out * (1 + _u(rng, cfg["crumple"]) * s * shade)[..., None]


def _spots(out, rng, s, cfg, d_edge, valid):
    h, w = out.shape[:2]
    n = int(_u(rng, cfg["spots"]) * s)
    if n <= 0:
        return out
    lam = rng.uniform(15, 50)
    layer = np.zeros((h, w), np.float32)
    placed, tries = 0, 0
    while placed < n and tries < n * 20:
        tries += 1
        x, y = int(rng.integers(w)), int(rng.integers(h))
        if not valid[y, x] or rng.random() > np.exp(-d_edge[y, x] / lam) + 0.08:
            continue
        r = rng.uniform(0.7, 3.0)
        for _ in range(1 if rng.random() < 0.7 else int(rng.integers(2, 6))):   # 일부는 뭉침
            cx, cy = x + rng.normal(0, 3 * r), y + rng.normal(0, 3 * r)
            cv2.circle(layer, (int(cx), int(cy)), max(1, int(round(r))), float(rng.uniform(0.4, 1.0)), -1)
        placed += 1
    layer = cv2.GaussianBlur(layer, (0, 0), 0.8)[..., None]
    brown = np.float32([30, 45, 65])
    return out * (1 - 0.85 * layer) + brown * 0.85 * layer


def _rim(out, rng, s, cfg, d_edge):
    h, w = out.shape[:2]
    width = _u(rng, cfg["rim_px"]) * (1.0 + 0.5 * fbm2d(h, w, rng, base_cells=15, octaves=3))
    mottle = np.clip(0.6 + 0.8 * fbm2d(h, w, rng, base_cells=40, octaves=3), 0, 1)
    a = (np.exp(-d_edge / np.maximum(width, 0.5)) * mottle * rng.uniform(0.6, 0.95) * s)[..., None]
    col = np.float32([28, 42, 58]) + 12 * fbm2d(h, w, rng, base_cells=60, octaves=2)[..., None]
    return out * (1 - a) + col * a


def apply_aging(img: np.ndarray, removed: np.ndarray, rng: np.random.Generator, cfg: dict[str, Any],
                strength: float = 1.0, rim: bool = True) -> np.ndarray:
    d_edge = dist_to_edge(removed)
    out = img.astype(np.float32)
    out = _discolor(out, rng, strength, cfg)
    out = _stains(out, rng, strength, cfg, d_edge)
    out = _crumple(out, rng, strength, cfg)
    out = _spots(out, rng, strength, cfg, d_edge, ~removed)
    if rim:
        out = _rim(out, rng, strength, cfg, d_edge)
    out = np.clip(out, 0, 255).astype(np.uint8)
    out[removed] = img[removed]
    return out
