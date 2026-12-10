"""목표 면적비 샘플링 → 손상 선택 → 임계값 이분 탐색 → 경계 효과 (템플릿 좌표계)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import numpy as np

from .aging import apply_aging
from .damages import Damage


@dataclass
class FlatSample:
    image: np.ndarray                   # BGR, 템플릿 크기
    remaining: np.ndarray               # bool, 남은 지폐 영역
    area_ratio: float                   # %
    target_ratio: Optional[float]
    damage_type: str
    damage_subtype: str
    params: dict[str, Any] = field(default_factory=dict)


def _u(rng: np.random.Generator, lohi) -> float:
    return float(rng.uniform(*lohi))


def sample_target(rng: np.random.Generator, rcfg: dict[str, Any],
                  verdict_weights: Optional[dict[str, float]] = None,
                  vcfg: Optional[dict[str, Any]] = None) -> Optional[float]:
    """목표 잔존 면적비 (%). None = 손상 없음.

    verdict_weights 가 있으면 (판정 균등 split) 판정을 먼저 뽑고 그 구간 안에서 면적비를 뽑는다.
    """
    if verdict_weights is not None:
        return _sample_by_verdict(rng, rcfg, verdict_weights, vcfg or {"full_min": 75.0, "half_min": 40.0})
    if rng.random() < float(rcfg["intact_prob"]):
        return None
    if rng.random() < float(rcfg["boundary_prob"]):
        c = float(rng.choice(rcfg["boundary_centers"]))
        wdt = float(rcfg["boundary_width"])
        return float(rng.uniform(c - wdt, c + wdt))
    bins = rcfg["bins"]
    wts = np.array([b[2] for b in bins], np.float64)
    lo, hi, _ = bins[int(rng.choice(len(bins), p=wts / wts.sum()))]
    return float(rng.uniform(lo, hi))


def _sample_by_verdict(rng, rcfg, weights, vcfg) -> Optional[float]:
    full_min, half_min = float(vcfg["full_min"]), float(vcfg["half_min"])
    lo_all = min(b[0] for b in rcfg["bins"])
    hi_all = max(b[1] for b in rcfg["bins"])
    names = list(weights)
    w = np.array([weights[k] for k in names], np.float64)
    verdict = names[int(rng.choice(len(names), p=w / w.sum()))]
    if verdict == "full" and rng.random() < float(rcfg.get("intact_share_in_full", 0.3)):
        return None
    bw = float(rcfg["boundary_width"])
    near = rng.random() < float(rcfg["boundary_prob"])
    if verdict == "full":
        lo, hi = (full_min, full_min + bw) if near else (full_min, hi_all)
    elif verdict == "half":
        if near:
            lo, hi = (half_min, half_min + bw) if rng.random() < 0.5 else (full_min - bw, full_min)
        else:
            lo, hi = half_min, full_min
    else:
        lo, hi = (half_min - bw, half_min) if near else (lo_all, half_min)
    # 판정 경계에 딱 붙으면 맞춤 오차로 옆 판정에 넘어가므로 허용 오차만큼 안쪽으로
    tol = float(rcfg["tolerance"])
    return float(rng.uniform(lo + tol, hi - tol))


def pick_damage(rng: np.random.Generator, damages: list[Damage], target: float = 100.0) -> Damage:
    usable = [d for d in damages if d.min_target <= target] or damages
    wts = np.array([d.weight for d in usable], np.float64)
    damages = usable
    return damages[int(rng.choice(len(damages), p=wts / wts.sum()))]


def cleanup(note: np.ndarray, removed: np.ndarray, min_hole_frac: float = 0.003) -> np.ndarray:
    """남은 영역을 한 덩어리로 정리. 떨어진 작은 조각은 버리고, 안쪽의 작은 구멍은 메운다."""
    remaining = note & ~removed
    n, lab, stats, _ = cv2.connectedComponentsWithStats(remaining.astype(np.uint8), connectivity=8)
    if n > 2:
        keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        remaining = lab == keep
    holes = note & ~remaining
    n, lab, stats, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=4)
    if n > 1:
        small = np.zeros(n, bool)
        small[1:] = stats[1:, cv2.CC_STAT_AREA] < min_hole_frac * note.sum()
        remaining |= small[lab]
        remaining &= note
    return remaining


def fit_threshold(fld: np.ndarray, note: np.ndarray, target: float, tol: float,
                  max_iter: int = 24, min_hole_frac: float = 0.003) -> tuple[np.ndarray, float]:
    """제거 = (fld < c). 남은 면적비가 target(%)에 가장 가까운 결과를 돌려준다."""
    vals = np.sort(fld[note])
    total = float(note.sum())
    lo, hi = 0.0, 1.0
    q = 1.0 - target / 100.0                            # 정리 전 기준 초기 추정
    best: tuple[float, np.ndarray, float] | None = None
    for _ in range(max_iter):
        c = vals[min(int(q * (len(vals) - 1)), len(vals) - 1)]
        remaining = cleanup(note, note & (fld < c), min_hole_frac)
        ratio = 100.0 * remaining.sum() / total
        err = abs(ratio - target)
        if best is None or err < best[0]:
            best = (err, remaining, ratio)
        if err <= tol:
            break
        if ratio > target:
            lo = q
        else:
            hi = q
        q = (lo + hi) / 2
    return best[1], best[2]


def make_flat(template: np.ndarray, note_mask: np.ndarray, damages: list[Damage],
              rng: np.random.Generator, rcfg: dict[str, Any],
              verdict_weights: Optional[dict[str, float]] = None,
              vcfg: Optional[dict[str, Any]] = None,
              acfg: Optional[dict[str, Any]] = None) -> FlatSample:
    """acfg: aging 설정. 있으면 손상 없음/부패 외 손상에 확률적으로 노화 효과를 입힌다."""
    note = note_mask > 0
    target = sample_target(rng, rcfg, verdict_weights, vcfg)
    if target is None:
        if acfg and rng.random() < float(acfg["on_intact_prob"]):   # 오인 유발: 낡았지만 면적 100%
            s = _u(rng, acfg["light_strength"])
            img = apply_aging(template, ~note, rng, acfg, strength=s, rim=True)
            return FlatSample(img, note.copy(), 100.0, None, "none", "intact_aged", {"aging": round(s, 3)})
        return FlatSample(template.copy(), note.copy(), 100.0, None, "none", "none")

    h, w = note.shape
    tol = float(rcfg["tolerance"])
    best = None
    for attempt in range(int(rcfg["max_attempts"])):
        dmg = pick_damage(rng, damages, target)
        shape = dmg.shape(h, w, rng)
        remaining, ratio = fit_threshold(shape.field, note, target, tol, min_hole_frac=dmg.min_hole_frac)
        if best is None or abs(ratio - target) < abs(best[2] - target):
            best = (dmg, shape, ratio, remaining, attempt)
        if abs(ratio - target) <= tol:
            break
    dmg, shape, ratio, remaining, attempt = best
    removed = note & ~remaining
    image = dmg.render(template.copy(), removed, rng, shape)
    params = {"damage": dmg.name, **shape.params, "attempts": attempt + 1}
    if acfg and dmg.name != "decay" and rng.random() < float(acfg["on_damaged_prob"]):
        s = _u(rng, acfg["light_strength"])
        image = apply_aging(image, ~note | removed, rng, acfg, strength=s, rim=True)
        params["aging"] = round(s, 3)
    return FlatSample(image, remaining, ratio, target, dmg.damage_type, shape.subtype, params)
