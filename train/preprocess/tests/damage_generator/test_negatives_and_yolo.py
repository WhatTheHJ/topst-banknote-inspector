"""하드 네거티브·방해물 합성 및 YOLO 라벨/dataset.yaml 출력 테스트."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import yaml

from common.image_io import save_png
from damage_generator.config import Config, load_config
from damage_generator.negatives import add_distractors_around_bill, compose_hard_negative_scene
from damage_generator.pipeline import plan_negative_jobs, run
from damage_generator.schema import CLASS_NAMES_8, class_id_and_name


def _make_sample_template(w: int = 280, h: int = 136) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(123)
    img = rng.integers(80, 210, size=(h, w, 3), dtype=np.uint8)
    mask = np.full((h, w), 255, dtype=np.uint8)
    return img, mask


def test_class_id_and_name_if06_order() -> None:
    expected = [
        (1000, "F", 0, "1000_F"),
        (1000, "B", 1, "1000_B"),
        (5000, "F", 2, "5000_F"),
        (5000, "B", 3, "5000_B"),
        (10000, "F", 4, "10000_F"),
        (10000, "B", 5, "10000_B"),
        (50000, "F", 6, "50000_F"),
        (50000, "B", 7, "50000_B"),
    ]
    for denom, side, eid, ename in expected:
        cid, cname = class_id_and_name(denom, side)
        assert cid == eid
        assert cname == ename


def test_hard_negatives_and_distractors() -> None:
    cfg = load_config()
    raw = copy.deepcopy(cfg.raw)
    rng = np.random.default_rng(11)
    bg = np.full((480, 640, 3), 120, dtype=np.uint8)

    neg_img, neg_types = compose_hard_negative_scene(bg, raw, rng)
    assert neg_img.shape == (480, 640, 3)
    assert neg_img.dtype == np.uint8
    assert len(neg_types) >= 1

    raw["negatives"]["distractor_prob"] = 1.0
    dist_img, added = add_distractors_around_bill(bg.copy(), [20, 20, 140, 100], raw, rng)
    assert dist_img.shape == (480, 640, 3)
    assert len(added) >= 1


def test_pipeline_run_e2e_with_yolo_and_negatives(tmp_path: Path) -> None:
    norm_dir = tmp_path / "normalized"
    out_dir = tmp_path / "damaged"
    review_dir = tmp_path / "review"

    tpl_img, tpl_mask = _make_sample_template(240, 120)
    manifest_rows = []
    for denom in (1000, 5000, 10000, 50000):
        for side in ("F", "B"):
            for i in range(40):
                sid = f"t_{denom}_{side}_{i}"
                rel_t = f"templates/{denom}/{side}/{sid}.png"
                rel_m = f"masks/{denom}/{side}/{sid}.png"
                save_png(norm_dir / rel_t, tpl_img)
                save_png(norm_dir / rel_m, tpl_mask)
                manifest_rows.append(
                    {
                        "sample_id": sid,
                        "dataset": "testds",
                        "original_file": f"orig_{denom}_{side}_{i}.jpg",
                        "denomination": denom,
                        "side": side,
                        "template_path": rel_t,
                        "mask_path": rel_m,
                        "status": "clean",
                    }
                )
    norm_dir.mkdir(parents=True, exist_ok=True)
    (norm_dir / "manifest.jsonl").write_text(
        "\n".join(json.dumps(r) for r in manifest_rows) + "\n",
        encoding="utf-8",
    )

    base_cfg = load_config()
    raw = copy.deepcopy(base_cfg.raw)
    raw["input"]["dir"] = str(norm_dir)
    raw["output"]["dir"] = str(out_dir)
    raw["output"]["review_dir"] = str(review_dir)
    raw["count_per_group"] = {"train": 2, "val": 1, "test": 1}
    raw["split"] = {"train": 0.5, "val": 0.25, "test": 0.25}
    raw["real_intact"]["fraction"] = 0.0
    raw["scene"]["backgrounds_dir"] = None
    raw["negatives"] = {
        "ratio": 0.5,
        "empty_bg_prob": 0.2,
        "max_objects": 2,
        "distractor_prob": 0.5,
    }
    cfg = Config(raw=raw)

    summary = run(cfg, workers=1, overwrite=True)

    assert summary["positive_samples"] == 32
    assert summary["negative_samples"] == 16
    assert summary["samples"] == 48
    assert summary["errors"] == 0

    ds_yaml = yaml.safe_load((out_dir / "dataset.yaml").read_text(encoding="utf-8"))
    assert ds_yaml["nc"] == 8
    assert [ds_yaml["names"][i] for i in range(8)] == CLASS_NAMES_8

    for sp in ("train", "val", "test"):
        assert (out_dir / "labels" / f"{sp}.jsonl").exists()

    txt_files = list((out_dir / "labels").rglob("*.txt"))
    assert len(txt_files) == 48
    pos_txt = [p for p in txt_files if not p.name.startswith("neg_")]
    neg_txt = [p for p in txt_files if p.name.startswith("neg_")]
    assert len(pos_txt) == 32
    assert len(neg_txt) == 16

    for p in neg_txt:
        assert p.read_text(encoding="utf-8").strip() == ""
    for p in pos_txt:
        parts = p.read_text(encoding="utf-8").strip().split()
        assert len(parts) == 5
        assert 0 <= int(parts[0]) < 8
        assert all(0.0 < float(v) <= 1.0 for v in parts[1:])

    # plan_negative_jobs deterministic check
    assert len(plan_negative_jobs(cfg, [])) == 0
