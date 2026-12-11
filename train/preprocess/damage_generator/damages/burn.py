"""탐: 불규칙한 경계로 타서 없어지고, 경계에 탄화 띠와 그을린 띠가 남음.

탄화 띠는 지폐 모양을 유지한 부분으로 보고 남은 면적에 포함한다 (한국은행: 재가 원형을
유지하면 면적으로 인정). 떨어져 나간 부분만 제거 영역이다.
"""
from __future__ import annotations

import numpy as np

from ..noise import fbm2d
from .base import Damage, DamageShape, coords, dist_to_removed, uniform


def _seed_point(where: str, h: int, w: int, rng: np.random.Generator) -> tuple[float, float]:
    if where == "corner":
        return (0.0 if rng.random() < 0.5 else w - 1.0), (0.0 if rng.random() < 0.5 else h - 1.0)
    if where == "inside":
        return rng.uniform(0.2, 0.8) * w, rng.uniform(0.2, 0.8) * h
    # edge: 둘레 위 임의 점
    p = rng.uniform(0, 2 * (w + h))
    if p < w:
        return p, 0.0
    if p < w + h:
        return w - 1.0, p - w
    if p < 2 * w + h:
        return p - w - h, h - 1.0
    return 0.0, p - 2 * w - h


class Burn(Damage):
    name = "burn"

    def shape(self, h, w, rng):
        L = float(max(h, w))
        where_p = self.cfg["seed_where"]
        keys = list(where_p)
        probs = np.array([where_p[k] for k in keys], np.float64)
        where = keys[int(rng.choice(len(keys), p=probs / probs.sum()))]
        n_seeds = 2 if rng.random() < 0.25 else 1
        seeds = [_seed_point(where, h, w, rng) for _ in range(n_seeds)]
        xx, yy = coords(h, w)
        d = np.full((h, w), np.inf, np.float32)
        for sx, sy in seeds:
            ax = rng.uniform(0.7, 1.4)                          # 번진 방향 비대칭
            d = np.minimum(d, np.sqrt(((xx - sx) * ax) ** 2 + ((yy - sy) / ax) ** 2) / L)
        amp = uniform(rng, self.cfg["warp_amp"])
        f = d + amp * fbm2d(h, w, rng, base_cells=rng.uniform(2.5, 5), octaves=5, persistence=0.55)
        return DamageShape(f.astype(np.float32), f"burn_{where}",
                           {"where": where, "seeds": [[round(x, 1), round(y, 1)] for x, y in seeds],
                            "warp_amp": round(amp, 4)})

    def render(self, img, removed, rng, shape):
        if not removed.any():
            return img
        h, w = removed.shape
        d = dist_to_removed(removed)
        wobble = 1.0 + 0.5 * fbm2d(h, w, rng, base_cells=20, octaves=3)
        char = uniform(rng, self.cfg["char_px"]) * wobble
        scorch = char + uniform(rng, self.cfg["scorch_px"]) * wobble
        out = img.astype(np.float32)

        # 그을린 띠: 누렇고 어둡게 (BGR 곱셈)
        s = np.clip(1.0 - (d - char) / np.maximum(scorch - char, 1.0), 0, 1) ** 1.5
        tint = np.array([0.45, 0.65, 0.85], np.float32)
        out = out * (1 - s[..., None] * (1 - tint))

        # 탄화 띠: 갈색 → 검정
        c = np.clip(1.0 - d / np.maximum(char, 0.5), 0, 1)
        brown = np.array([25, 45, 70], np.float32)
        black = np.array([18, 18, 20], np.float32)
        col = brown * (1 - c[..., None]) + black * c[..., None]
        col = col + 10.0 * fbm2d(h, w, rng, base_cells=60, octaves=2)[..., None]
        a = np.clip(c * 1.6, 0, 1)[..., None] * rng.uniform(0.85, 1.0)
        out = out * (1 - a) + col * a
        out[removed] = img[removed]
        return np.clip(out, 0, 255).astype(np.uint8)
