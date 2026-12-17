"""찢김: 지폐를 가로지르는 들쭉날쭉한 경계로 한쪽이 떨어져 나감."""
from __future__ import annotations

import numpy as np

from ..noise import fbm1d, fbm2d
from .base import Damage, DamageShape, add_fiber_edge, coords, uniform


class Tear(Damage):
    name = "tear"

    def shape(self, h, w, rng):
        L = float(max(h, w))
        # 대부분 긴 변을 가로질러 찢음 (경계선이 세로에 가까움), 일부는 임의 방향
        if rng.random() < 0.65:
            theta = rng.normal(0.0, np.deg2rad(20)) + (np.pi if rng.random() < 0.5 else 0.0)
        else:
            theta = rng.uniform(0, 2 * np.pi)
        n = np.array([np.cos(theta), np.sin(theta)], np.float32)
        xx, yy = coords(h, w)
        px, py = xx - w / 2, yy - h / 2
        along = (px * n[0] + py * n[1]) / L                  # 경계에 수직
        tang = (-px * n[1] + py * n[0]) / L                  # 경계 방향
        amp = uniform(rng, self.cfg["jag_amp"])
        n_samples = 1024
        jag = fbm1d(n_samples, rng, base_cells=rng.uniform(3, 8), octaves=6, persistence=0.55)
        idx = np.clip(((tang + 0.75) / 1.5 * (n_samples - 1)).astype(np.int32), 0, n_samples - 1)
        f = along + amp * jag[idx] + 0.15 * amp * fbm2d(h, w, rng, base_cells=40, octaves=2)
        return DamageShape(f.astype(np.float32), "tear",
                           {"theta_deg": round(float(np.rad2deg(theta)) % 360, 1), "jag_amp": round(amp, 4)})

    def render(self, img, removed, rng, shape):
        return add_fiber_edge(img, removed, uniform(rng, self.cfg["fiber_px"]), rng)
