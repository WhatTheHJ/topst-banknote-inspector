"""부패: 습기로 둘레 전체가 불규칙하게 삭고, 군데군데 크게 떨어지거나 구멍이 남.

면적 제거 = 가장자리까지 거리 x 위치별 깊이 + 부스러진 고주파 노이즈 (+ 큰 덩어리, 구멍).
질감 = 노화 효과(aging) 전부를 강하게 (갈변 테두리, 곰팡이 점, 물 얼룩, 변색, 구김).
"""
from __future__ import annotations

import numpy as np

from ..aging import apply_aging
from ..noise import fbm2d
from .base import Damage, DamageShape, coords, uniform


class Decay(Damage):
    name = "decay"
    min_hole_frac = 0.0002                   # 삭아서 생긴 작은 구멍은 메우지 않음

    def __init__(self, cfg):
        super().__init__(cfg)
        self.aging_cfg: dict = {}             # compose 에서 aging 설정을 넣어 줌

    def shape(self, h, w, rng):
        L = float(max(h, w))
        xx, yy = coords(h, w)
        k = rng.uniform(*self.cfg["edge_depth"], 4)        # 변마다 삭은 깊이 (작을수록 깊게)
        d = np.minimum.reduce([xx * k[0], (w - 1 - xx) * k[1], yy * k[2], (h - 1 - yy) * k[3]]) / L
        var = uniform(rng, self.cfg["depth_var"])
        f = d * np.exp(var * fbm2d(h, w, rng, base_cells=rng.uniform(2.5, 5), octaves=3))
        crumb = uniform(rng, self.cfg["crumb_amp"])
        f = f + crumb * fbm2d(h, w, rng, base_cells=rng.uniform(25, 45), octaves=3)
        params = {"edge_depth": [round(float(v), 2) for v in k], "depth_var": round(var, 3),
                  "crumb_amp": round(crumb, 4)}
        if rng.random() < float(self.cfg["chunk_prob"]):     # 크게 떨어져 나간 덩어리
            p = rng.uniform(0, 2 * (w + h))
            px, py = ((p, 0.0) if p < w else (w - 1.0, p - w) if p < w + h
                      else (p - w - h, h - 1.0) if p < 2 * w + h else (0.0, p - 2 * w - h))
            kc = rng.uniform(0.25, 0.6)
            chunk = np.sqrt((xx - px) ** 2 + (yy - py) ** 2) / L * kc - rng.uniform(0.0, 0.02)
            chunk = chunk + 1.5 * crumb * fbm2d(h, w, rng, base_cells=30, octaves=3)
            f = np.minimum(f, chunk)
            params["chunk"] = [round(px, 1), round(py, 1)]
        n_holes = int(rng.integers(self.cfg["holes"][0], self.cfg["holes"][1] + 1))
        warp = fbm2d(h, w, rng, base_cells=60, octaves=3) if n_holes else None
        for _ in range(n_holes):                             # 작은 구멍 (경계가 불규칙하게)
            hx, hy = rng.uniform(0.04, 0.96) * w, rng.uniform(0.08, 0.92) * h
            sig, ax = rng.uniform(2.0, 6.0), rng.uniform(0.6, 1.6)
            r = np.sqrt(((xx - hx) * ax) ** 2 + ((yy - hy) / ax) ** 2) / sig
            r = r * (1.0 + 0.9 * warp)
            bump = np.exp(-0.5 * r ** 2)
            f = f - bump * float(f[int(hy), int(hx)]) * rng.uniform(0.6, 1.0)
        params["holes"] = n_holes
        return DamageShape(f.astype(np.float32), "decay", params)

    def render(self, img, removed, rng, shape):
        return apply_aging(img, removed, rng, self.aging_cfg, strength=rng.uniform(0.7, 1.0), rim=True)
