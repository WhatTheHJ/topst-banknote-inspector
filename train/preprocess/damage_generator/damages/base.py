"""손상 유형 공통 인터페이스.

모든 '면적을 줄이는' 손상은 지폐 템플릿 크기의 스칼라 필드 F 를 만든다.
제거 영역 = (F < c). c 를 키우면 제거 영역이 단조 증가하므로, compose 단계에서
c 를 이분 탐색해 목표 잔존 면적비에 맞춘다. 손상 모양(방향, 들쭉날쭉함 등)은
필드를 만들 때 정해지고, 강도는 c 하나로만 조절된다.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from ..noise import fbm2d


@dataclass
class DamageShape:
    field: np.ndarray                      # float32 (h, w). 작을수록 먼저 제거됨
    subtype: str                           # 세부 유형 (분석용)
    params: dict[str, Any] = field(default_factory=dict)


class Damage(ABC):
    name: str = ""
    min_hole_frac: float = 0.003             # 이보다 작은 안쪽 구멍은 메움 (지폐 면적 대비)

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.damage_type: str = cfg["damage_type"]
        self.weight: float = float(cfg.get("weight", 1.0))
        self.min_target: float = float(cfg.get("min_target", 0.0))   # 이 면적비 미만 목표에는 쓰지 않음

    @abstractmethod
    def shape(self, h: int, w: int, rng: np.random.Generator) -> DamageShape:
        """손상 모양 필드 생성."""

    def render(self, img: np.ndarray, removed: np.ndarray, rng: np.random.Generator,
               shape: DamageShape) -> np.ndarray:
        """남은 부분의 경계 효과 (섬유, 탄화 등). 기본은 없음. img 는 BGR uint8."""
        return img


# ---- 공용 도우미 ----

def uniform(rng: np.random.Generator, lohi) -> float:
    lo, hi = lohi
    return float(rng.uniform(lo, hi))


def coords(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return xx, yy


def dist_to_removed(removed: np.ndarray) -> np.ndarray:
    """남은 픽셀에서 가장 가까운 제거 픽셀까지 거리 (px). 제거 영역이 없으면 큰 값."""
    if not removed.any():
        return np.full(removed.shape, 1e6, np.float32)
    keep = np.where(removed, 0, 255).astype(np.uint8)
    return cv2.distanceTransform(keep, cv2.DIST_L2, 5)


def add_fiber_edge(img: np.ndarray, removed: np.ndarray, width_px: float,
                   rng: np.random.Generator) -> np.ndarray:
    """찢긴 경계의 흰 종이 섬유 띠."""
    h, w = removed.shape
    d = dist_to_removed(removed)
    wmap = width_px * (1.0 + 0.6 * fbm2d(h, w, rng, base_cells=30, octaves=3))
    alpha = np.clip(1.0 - d / np.maximum(wmap, 0.3), 0, 1) * rng.uniform(0.55, 0.9)
    alpha[removed] = 0
    paper = np.array([rng.uniform(215, 240)] * 3, np.float32) + rng.uniform(-6, 6, 3).astype(np.float32)
    grain = 8.0 * fbm2d(h, w, rng, base_cells=80, octaves=2)[..., None]
    out = img.astype(np.float32) * (1 - alpha[..., None]) + (paper + grain) * alpha[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)
