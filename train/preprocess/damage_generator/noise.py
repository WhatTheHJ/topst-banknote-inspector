"""절차적 노이즈 (외부 의존성 없이 값 노이즈 + fBm)."""
from __future__ import annotations

import cv2
import numpy as np


def fbm2d(h: int, w: int, rng: np.random.Generator, base_cells: float = 4.0,
          octaves: int = 4, persistence: float = 0.5) -> np.ndarray:
    """(h, w) 크기의 부드러운 2D 노이즈, 대략 [-1, 1]. base_cells = 긴 변 방향 격자 수."""
    out = np.zeros((h, w), np.float32)
    amp, total = 1.0, 0.0
    cells = base_cells
    for _ in range(octaves):
        gw = max(2, int(round(cells)) + 1)
        gh = max(2, int(round(cells * h / max(w, 1))) + 1)
        grid = rng.uniform(-1, 1, (gh, gw)).astype(np.float32)
        out += amp * cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
        total += amp
        amp *= persistence
        cells *= 2.0
    return out / total


def fbm1d(n: int, rng: np.random.Generator, base_cells: float = 6.0,
          octaves: int = 5, persistence: float = 0.55) -> np.ndarray:
    """길이 n 의 1D 노이즈, 대략 [-1, 1]."""
    return fbm2d(1, n, rng, base_cells, octaves, persistence)[0]
