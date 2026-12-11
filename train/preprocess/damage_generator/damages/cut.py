"""자름: 가위로 자른 깔끔한 직선 또는 완만한 곡선 경계."""
from __future__ import annotations

import numpy as np

from .base import Damage, DamageShape, coords, uniform


class Cut(Damage):
    name = "cut"

    def shape(self, h, w, rng):
        L = float(max(h, w))
        theta = rng.uniform(0, 2 * np.pi)
        n = np.array([np.cos(theta), np.sin(theta)], np.float32)
        xx, yy = coords(h, w)
        px, py = xx - w / 2, yy - h / 2
        along = (px * n[0] + py * n[1]) / L
        tang = (-px * n[1] + py * n[0]) / L
        amp = uniform(rng, self.cfg["curve_amp"])
        freq, phase = rng.uniform(0.3, 1.2), rng.uniform(0, 2 * np.pi)
        f = along + amp * np.sin(2 * np.pi * freq * tang + phase)
        return DamageShape(f.astype(np.float32), "cut" if amp < 0.01 else "cut_curved",
                           {"theta_deg": round(float(np.rad2deg(theta)), 1), "curve_amp": round(amp, 4)})
