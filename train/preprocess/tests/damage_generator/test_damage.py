import cv2
import numpy as np
import pytest

from damage_generator.compose import cleanup, fit_threshold, make_flat
from damage_generator.config import load_config
from damage_generator.damages import REGISTRY, build_damages
from damage_generator.loader import BaseNote, assign_split
from damage_generator.pipeline import plan_jobs
from damage_generator.scene import render_scene
from damage_generator.schema import verdict_of

CFG = load_config()
H, W = 272, 592


def _note(seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((H, W, 3), (200, 220, 180), np.uint8)
    for _ in range(40):
        x, y = int(rng.integers(0, W)), int(rng.integers(0, H))
        cv2.circle(img, (x, y), int(rng.integers(5, 30)), tuple(int(v) for v in rng.integers(0, 150, 3)), -1)
    return img, np.full((H, W), 255, np.uint8)


@pytest.mark.parametrize("name", sorted(REGISTRY))
@pytest.mark.parametrize("target", [20.0, 40.0, 75.0, 95.0])
def test_fit_hits_target_and_stays_one_piece(name, target):
    dmg = REGISTRY[name](CFG["damages"][name])
    if target < dmg.min_target:
        pytest.skip("이 손상은 해당 면적비에 쓰지 않음")
    note = np.ones((H, W), bool)
    for seed in range(3):
        shape = dmg.shape(H, W, np.random.default_rng(seed))
        remaining, ratio = fit_threshold(shape.field, note, target, tol=0.5, min_hole_frac=dmg.min_hole_frac)
        assert abs(ratio - target) <= 1.0, (name, seed, ratio)
        assert ratio == pytest.approx(100.0 * remaining.sum() / note.sum())
        n, _ = cv2.connectedComponents(remaining.astype(np.uint8), connectivity=8)
        assert n == 2  # 배경 + 한 덩어리


def test_cleanup_drops_islands_and_fills_small_holes():
    note = np.ones((100, 200), bool)
    removed = np.zeros_like(note)
    removed[:, 100:110] = True          # 오른쪽 조각을 떼어 냄 → 작은 쪽 버림
    removed[50, 20] = True              # 작은 구멍 → 메움
    rem = cleanup(note, removed)
    assert not rem[:, 110:].any() and rem[50, 20] and rem[:, :100].all()


def test_make_flat_intact_and_damaged():
    tpl, mask = _note()
    dmgs = build_damages(CFG["damages"], CFG["aging"])
    rcfg = dict(CFG["ratio"], intact_prob=1.0)
    s = make_flat(tpl, mask, dmgs, np.random.default_rng(0), rcfg)
    assert s.area_ratio == 100.0 and s.damage_type == "none" and s.remaining.all()
    rcfg = dict(CFG["ratio"], intact_prob=0.0)
    for seed in range(10):
        s = make_flat(tpl, mask, dmgs, np.random.default_rng(seed), rcfg)
        assert s.damage_type in ("tear", "burn")
        assert abs(s.area_ratio - s.target_ratio) <= 1.0
        assert s.image.shape == tpl.shape and s.image.dtype == np.uint8


def test_scene_mask_matches_area_ratio():
    tpl, mask = _note()
    dmgs = build_damages(CFG["damages"], CFG["aging"])
    rcfg = dict(CFG["ratio"], intact_prob=0.0)
    for seed in range(5):
        rng = np.random.default_rng(seed)
        s = make_flat(tpl, mask, dmgs, rng, rcfg)
        img, m, quad, _ = render_scene(s.image, s.remaining, rng, CFG["scene"], CFG["camera"], [])
        assert img.shape == (480, 640, 3) and m.shape == (480, 640)
        assert set(np.unique(m)) <= {0, 255}
        assert (quad >= 0).all() and (quad[:, 0] <= 640).all() and (quad[:, 1] <= 480).all()
        full = cv2.fillConvexPoly(np.zeros((480, 640), np.uint8), np.int32(np.round(quad)), 1).sum()
        scene_ratio = 100.0 * (m > 0).sum() / full
        assert scene_ratio == pytest.approx(s.area_ratio, abs=3.0)  # 원근 변환으로 면적이 조금 달라짐


def test_verdict_boundaries():
    assert verdict_of(75.0, 75, 40) == "full"
    assert verdict_of(74.99, 75, 40) == "half"
    assert verdict_of(40.0, 75, 40) == "half"
    assert verdict_of(39.99, 75, 40) == "void"


def test_split_is_deterministic_and_balanced():
    r = CFG["split"]
    assert assign_split("km1/a.jpg", r, 1) == assign_split("km1/a.jpg", r, 1)
    splits = [assign_split(f"x/{i}.jpg", r, 1) for i in range(5000)]
    assert splits.count("train") / 5000 == pytest.approx(0.8, abs=0.03)


def test_plan_jobs_balances_groups_and_keeps_photos_in_one_split():
    bases = [BaseNote(f"s{i}_b{b}", "d", f"p{i}.jpg", denom, "F", None, None)
             for denom, n in ((1000, 300), (5000, 80)) for i in range(n) for b in range(2)]
    jobs = plan_jobs(CFG, bases, fraction=0.1)
    per = {}
    for j in jobs:
        per.setdefault((j.base.denomination, j.split), 0)
        per[(j.base.denomination, j.split)] += 1
    assert per[(1000, "train")] == per[(5000, "train")] == 250
    photo_split = {}
    for j in jobs:
        assert photo_split.setdefault(j.base.original_file, j.split) == j.split
    assert len({j.sample_id for j in jobs}) == len(jobs)


def test_balanced_verdict_sampling():
    from damage_generator.compose import sample_target
    rng = np.random.default_rng(0)
    vw = {"full": 1 / 3, "half": 1 / 3, "void": 1 / 3}
    got = []
    for _ in range(6000):
        t = sample_target(rng, CFG["ratio"], vw, CFG["verdict"])
        got.append("full" if t is None else verdict_of(t, 75, 40))
    for v in ("full", "half", "void"):
        assert got.count(v) / len(got) == pytest.approx(1 / 3, abs=0.03)


def test_plan_jobs_real_intact_and_balanced_test():
    bases = [BaseNote(f"s{i}", "km1" if i % 2 else "md", f"p{i}.jpg", 1000, "F", None, None,
                      f"p{i}.jpg", "train", ((0, 0), (1, 0), (1, 1), (0, 1)), 1) for i in range(400)]
    jobs = plan_jobs(CFG, bases, fraction=0.1)
    train = [j for j in jobs if j.split == "train"]
    real = [j for j in train if j.kind == "real_intact"]
    assert len(real) == round(len(train) * CFG["real_intact"]["fraction"])
    assert all(j.base.dataset == "km1" for j in real)
    test = [j for j in jobs if j.split == "test" and j.kind == "synthetic"]
    assert test and all(j.verdict_weights is not None for j in test)
    assert all(j.verdict_weights is None for j in train)


def test_aging_keeps_area_and_changes_look():
    from damage_generator.compose import make_flat
    tpl, mask = _note()
    dmgs = build_damages(CFG["damages"], CFG["aging"])
    rcfg = dict(CFG["ratio"], intact_prob=1.0)
    acfg = dict(CFG["aging"], on_intact_prob=1.0)
    s = make_flat(tpl, mask, dmgs, np.random.default_rng(0), rcfg, acfg=acfg)
    assert s.damage_subtype == "intact_aged" and s.area_ratio == 100.0 and s.remaining.all()
    assert np.abs(s.image.astype(int) - tpl).mean() > 3


def test_decay_respects_min_target():
    from damage_generator.compose import pick_damage
    dmgs = build_damages(CFG["damages"], CFG["aging"])
    rng = np.random.default_rng(0)
    assert all(pick_damage(rng, dmgs, 20.0).name != "decay" for _ in range(300))
    assert any(pick_damage(rng, dmgs, 60.0).name == "decay" for _ in range(300))
