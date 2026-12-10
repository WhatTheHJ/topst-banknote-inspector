"""[7] 방향 정렬: 앞/뒷면 구분 + 위아래 뒤집힘(180°) 보정 + 내용 일치도.

권종×면별 기준 템플릿(references/{권종}_{F|B}.png)과 셀 단위 정규화 상호상관(NCC)으로 비교한다.
  - 템플릿을 6x3 셀로 나누고, 기준 템플릿에서 무늬가 있는 셀(표준편차가 중앙값의 절반 이상)만 쓴다
    (워터마크 자리 같은 빈 영역은 조명에 따라 점수가 흔들리기 때문).
  - 셀 점수 평균이 가장 높은 (면, 방향) 조합을 고른다.
  - 셀 점수 최솟값은 "내용 일치도"로 2차 필터에서 쓴다. 지폐 일부가 잘렸거나 손가락에 가려졌거나
    분할이 틀어지면 특정 셀이 크게 어긋나서 최솟값이 떨어진다.
이 데이터셋은 증강으로 좌우/상하 반전된 이미지가 섞여 있어서, 180° 회전 외에
좌우 반전(hflip)·상하 반전(vflip)도 후보로 놓는다.
기준 템플릿이 없으면 방향은 손대지 않고 "unverified"로 표시한다.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from common.image_io import read_image

DESC_SIZE = (240, 108)
GRID = (6, 3)  # (가로 셀, 세로 셀)
TEXTURE_FRACTION = 0.5

# 모두 자기 자신이 역변환(involution)이라 같은 함수로 되돌릴 수 있다
VARIANTS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "identity": lambda a: a,
    "rot180": lambda a: cv2.rotate(a, cv2.ROTATE_180),
    "hflip": lambda a: cv2.flip(a, 1),
    "vflip": lambda a: cv2.flip(a, 0),
}


def _prep(img: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    g = cv2.resize(g, DESC_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)
    return cv2.GaussianBlur(g, (5, 5), 0)


def cells(img: np.ndarray) -> np.ndarray:
    """(셀 수, 셀 픽셀 수) - 셀마다 평균 0, 표준편차 1로 정규화."""
    g = _prep(img)
    H, W = g.shape
    nx, ny = GRID
    out = np.stack([g[j * H // ny:(j + 1) * H // ny, i * W // nx:(i + 1) * W // nx].ravel()
                    for j in range(ny) for i in range(nx)])
    return out


def _normalize(c: np.ndarray) -> np.ndarray:
    c = c - c.mean(axis=1, keepdims=True)
    return c / (c.std(axis=1, keepdims=True) + 1e-6)


def descriptor(img: np.ndarray) -> np.ndarray:
    """전역 NCC용 벡터 (기준 템플릿 합성 시 정렬에 사용)."""
    g = _prep(img).ravel()
    g = g - g.mean()
    return g / (g.std() + 1e-6)


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / a.size)


@dataclass
class Reference:
    cells: np.ndarray     # 정규화된 셀
    textured: np.ndarray  # bool 마스크
    lab_ab: np.ndarray    # Lab a*, b* 평균 (색 차이 비교용)
    desc: np.ndarray      # 전역 descriptor (같은 사진 판별 시 도안 성분 제거용)

    @classmethod
    def from_image(cls, img: np.ndarray) -> "Reference":
        c = cells(img)
        sd = c.std(axis=1)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
        return cls(_normalize(c), sd >= TEXTURE_FRACTION * np.median(sd), lab[:, 1:].mean(axis=0),
                   descriptor(img))

    def cell_scores(self, img: np.ndarray) -> np.ndarray:
        c = _normalize(cells(img))
        return (c * self.cells).mean(axis=1)[self.textured]


@dataclass
class OrientationResult:
    side: str
    variant: str
    score: float          # 무늬 셀 NCC 평균
    min_cell: float       # 무늬 셀 NCC 최솟값 (내용 일치도)
    margin: float         # 1등과 2등(다른 면/방향) 평균 점수 차

    @property
    def rotated_180(self) -> bool:
        return self.variant == "rot180"

    @property
    def mirrored(self) -> bool:
        return self.variant in ("hflip", "vflip")


class ReferenceBank:
    def __init__(self, ref_dir: Path) -> None:
        self.refs: dict[int, dict[str, Reference]] = {}
        if ref_dir.is_dir():
            for p in sorted(ref_dir.glob("*_[FB].png")):
                denom, side = p.stem.split("_")
                img = read_image(p)
                if img is not None:
                    self.refs.setdefault(int(denom), {})[side] = Reference.from_image(img)

    def has(self, denom: int) -> bool:
        return bool(self.refs.get(denom))

    def get(self, denom: int, side: str) -> Optional[Reference]:
        return self.refs.get(denom, {}).get(side)

    def match(self, template: np.ndarray, denom: int) -> Optional[OrientationResult]:
        sides = self.refs.get(denom)
        if not sides:
            return None
        scored = []
        for vname, fn in VARIANTS.items():
            t = fn(template)
            for side, ref in sides.items():
                s = ref.cell_scores(t)
                scored.append((float(s.mean()), float(s.min()), side, vname))
        scored.sort(reverse=True)
        best = scored[0]
        second = scored[1][0] if len(scored) > 1 else -1.0
        return OrientationResult(side=best[2], variant=best[3], score=best[0], min_cell=best[1],
                                 margin=best[0] - second)


def apply_variant(img: np.ndarray, variant: str) -> np.ndarray:
    return np.ascontiguousarray(VARIANTS[variant](img))
