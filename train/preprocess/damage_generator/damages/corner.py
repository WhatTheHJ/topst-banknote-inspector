"""모서리 손실: 귀퉁이가 찢기거나 잘려 나감."""
from __future__ import annotations

import numpy as np

from ..noise import fbm1d, fbm2d
from .base import Damage, DamageShape, add_fiber_edge, coords, uniform


class Corner(Damage):
    name = "corner"

    def shape(self, h, w, rng):
        L = float(max(h, w))
        ci = int(rng.integers(4))
        cx, cy = (0.0 if ci in (0, 3) else w - 1.0), (0.0 if ci in (0, 1) else h - 1.0)
        xx, yy = coords(h, w)
        u, v = np.abs(xx - cx) / L, np.abs(yy - cy) / L
        a, b = rng.uniform(0.6, 1.6), rng.uniform(0.6, 1.6)   # 잘린 선의 기울기
        f = a * u + b * v
        jagged = rng.random() < float(self.cfg["jagged_prob"])
        params = {"corner": ["tl", "tr", "br", "bl"][ci], "slope": [round(a, 3), round(b, 3)], "jagged": jagged}
        if jagged:
            amp = uniform(rng, self.cfg["jag_amp"])
            n_samples = 1024
            jag = fbm1d(n_samples, rng, base_cells=rng.uniform(3, 7), octaves=6)
            t = (b * u - a * v) / (a + b)                        # 경계선 방향 좌표
            idx = np.clip(((t + 1.0) / 2.0 * (n_samples - 1)).astype(np.int32), 0, n_samples - 1)
            f = f + amp * jag[idx] + 0.15 * amp * fbm2d(h, w, rng, base_cells=40, octaves=2)
            params["jag_amp"] = round(amp, 4)
        return DamageShape(f.astype(np.float32), "corner_torn" if jagged else "corner_cut", params)

    def render(self, img, removed, rng, shape):
        if shape.params.get("jagged"):
            return add_fiber_edge(img, removed, uniform(rng, self.cfg["fiber_px"]), rng)
        return img
