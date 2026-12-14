"""정규화 템플릿 로드 -> 손상 합성 -> 장면 합성(+방해물/하드 네거티브) -> 저장 파이프라인.

  [1] 원본 로드 + 원본 사진 단위 split 배정   loader.py
  [2] 작업 계획: 권종x면 그룹마다 split별 개수를 맞추고 원본을 고르게 돌려 씀
      (일부는 실제 촬영 사진의 손상 없는 지폐 = real_intact)
  [3] 목표 면적비 → 손상 모양 → 임계값 맞춤     compose.py, damages/
  [4] 배경 위에 원근 변환 + 웹캠 열화 + 방해물   scene.py, negatives.py
  [5] 저장 (이미지, 마스크, YOLO 라벨, jsonl, dataset.yaml, 요약)  writer.py
"""
from __future__ import annotations

import logging
import math
import multiprocessing as mp
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

from .compose import make_flat
from .config import SPLITS, Config
from .damages import build_damages
from .loader import BaseNote, RawPhotoReader, assign_split, load_bases, load_note
from .negatives import add_distractors_around_bill, compose_hard_negative_scene
from .scene import list_backgrounds, photo_background, procedural_background, render_real, render_scene
from .schema import Label, class_id_and_name, verdict_of
from . import writer

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Job:
    sample_id: str
    split: str
    base: Optional[BaseNote]
    seed: tuple[int, ...]
    kind: str = "synthetic"                          # synthetic / real_intact / hard_negative
    verdict_weights: Optional[tuple[tuple[str, float], ...]] = None   # 판정 균등 split


def is_real_candidate(b: BaseNote, rcfg: dict) -> bool:
    """실사 손상 없음 샘플로 쓸 수 있는 원본: 비율이 보존된 데이터셋, 사진 속 지폐 1장."""
    return (b.dataset in rcfg.get("datasets", []) and len(b.corners_xy) == 4 and b.source_file
            and (b.n_boxes == 1 or not rcfg.get("single_note_only", True)))


def plan_jobs(cfg: Config, bases: list[BaseNote], fraction: float = 1.0) -> list[Job]:
    """split 은 원본 사진 단위. 그룹(권종x면)마다 split별 개수를 맞추고 원본을 고르게 돌려 쓴다."""
    by: dict[tuple[int, str, str], list[BaseNote]] = defaultdict(list)
    for b in bases:
        by[(b.denomination, b.side, assign_split(b.photo_key, cfg["split"], cfg.seed))].append(b)
    rcfg = cfg.raw.get("real_intact") or {}
    real_frac = float(rcfg.get("fraction", 0.0))
    balanced = set(cfg.raw.get("balanced_verdict_splits") or [])
    groups = sorted({b.group for b in bases})
    jobs: list[Job] = []
    for gi, (denom, side) in enumerate(groups):
        for si, split in enumerate(SPLITS):
            pool = by.get((denom, side, split), [])
            n = int(cfg["count_per_group"][split])
            n = max(1, math.ceil(n * fraction)) if n else 0
            if not pool:
                if n:
                    log.warning("%s_%s %s: 원본 없음 → 건너뜀", denom, side, split)
                continue
            real_pool = [b for b in pool if is_real_candidate(b, rcfg)]
            n_real = round(n * real_frac) if real_pool else 0
            vw = None
            if split in balanced:                    # 실사(=full)까지 합쳐 판정이 1/3씩 되도록
                n_real = min(n_real, n // 3)
                n_syn = max(n - n_real, 1)
                full = max(n / 3 - n_real, 0.0) / n_syn
                vw = (("full", full), ("half", (1 - full) / 2), ("void", (1 - full) / 2))
            order = np.random.default_rng([cfg.seed, gi, si]).permutation(len(pool))
            real_order = np.random.default_rng([cfg.seed, gi, si, 1]).permutation(len(real_pool))
            for k in range(n):
                seed = (cfg.seed, denom, si, k)
                sid = f"{denom}_{side}_{split}_{k:05d}"
                if k < n_real:
                    jobs.append(Job(sid, split, real_pool[real_order[k % len(real_pool)]], seed, "real_intact"))
                else:
                    jobs.append(Job(sid, split, pool[order[(k - n_real) % len(pool)]], seed, "synthetic", vw))
    return jobs


def plan_negative_jobs(cfg: Config, pos_jobs: list[Job]) -> list[Job]:
    """양성 작업 수 대비 비지폐 하드 네거티브 작업 목록을 split 별로 계획한다."""
    neg_cfg = cfg.raw.get("negatives") or {}
    neg_ratio = float(neg_cfg.get("ratio", 0.0))
    if neg_ratio <= 0.0:
        return []
    pos_counts = Counter(j.split for j in pos_jobs)
    neg_jobs: list[Job] = []
    for si, split in enumerate(SPLITS):
        n_pos = pos_counts.get(split, 0)
        n_neg = round(n_pos * neg_ratio)
        for k in range(n_neg):
            seed = (cfg.seed, 999999, si, k)
            sid = f"neg_{split}_{k:05d}"
            neg_jobs.append(Job(sid, split, None, seed, "hard_negative"))
    return neg_jobs


def _mask_to_bbox_xyxy(mask: np.ndarray, fallback_quad: Optional[np.ndarray], width: int, height: int) -> list[int]:
    ys, xs = np.where(mask > 127)
    if ys.size > 0:
        x1 = int(max(0, min(width - 2, int(xs.min()))))
        y1 = int(max(0, min(height - 2, int(ys.min()))))
        x2 = int(max(x1 + 1, min(width, int(xs.max()) + 1)))
        y2 = int(max(y1 + 1, min(height, int(ys.max()) + 1)))
        return [x1, y1, x2, y2]
    if fallback_quad is not None and len(fallback_quad) > 0:
        x1 = int(max(0, min(width - 2, math.floor(float(fallback_quad[:, 0].min())))))
        y1 = int(max(0, min(height - 2, math.floor(float(fallback_quad[:, 1].min())))))
        x2 = int(max(x1 + 1, min(width, math.ceil(float(fallback_quad[:, 0].max())))))
        y2 = int(max(y1 + 1, min(height, math.ceil(float(fallback_quad[:, 1].max())))))
        return [x1, y1, x2, y2]
    return [0, 0, width, height]


def _bbox_xyxy_to_xywhn(bbox: Sequence[int], width: int, height: int) -> list[float]:
    x1, y1, x2, y2 = bbox
    cx = ((x1 + x2) * 0.5) / max(width, 1)
    cy = ((y1 + y2) * 0.5) / max(height, 1)
    bw = (x2 - x1) / max(width, 1)
    bh = (y2 - y1) / max(height, 1)
    return [
        round(float(np.clip(cx, 0.0, 1.0)), 6),
        round(float(np.clip(cy, 0.0, 1.0)), 6),
        round(float(np.clip(bw, 0.0, 1.0)), 6),
        round(float(np.clip(bh, 0.0, 1.0)), 6),
    ]


# ---- 작업자 프로세스 ----

_W: dict = {}


def _init_worker(cfg: Config, out_dir: Path) -> None:
    _W["cfg"] = cfg
    _W["out"] = out_dir
    _W["damages"] = build_damages(cfg["damages"], cfg.raw.get("aging"))
    _W["backgrounds"] = list_backgrounds(cfg.backgrounds_dir)
    _W["raw"] = None


def _raw_reader(cfg: Config) -> RawPhotoReader:
    if _W.get("raw") is None:
        _W["raw"] = RawPhotoReader((cfg.raw.get("real_intact") or {}).get("normalize_config"))
    return _W["raw"]


def generate(job: Job, cfg: Config, damages, backgrounds, out_dir: Optional[Path],
             raw_reader: Optional[RawPhotoReader] = None) -> tuple[dict, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(list(job.seed))
    scfg = cfg["scene"]
    W, H = int(scfg["size"][0]), int(scfg["size"][1])

    if job.kind == "hard_negative":
        if backgrounds and rng.random() < float(scfg.get("photo_background_prob", 0.0)):
            bg = photo_background(backgrounds[int(rng.integers(len(backgrounds)))], W, H, rng)
        else:
            bg, _ = procedural_background(W, H, rng)
        img, neg_types = compose_hard_negative_scene(bg, cfg.raw, rng)
        scene_mask = np.zeros((H, W), dtype=np.uint8)
        label = Label(
            sample_id=job.sample_id, split=job.split, denomination=0, side="N",
            area_ratio=0.0, verdict="none", damage_type="none",
            damage_subtype="+".join(neg_types) if neg_types else "empty_bg",
            target_ratio=None,
            image_path=f"images/{job.split}/{job.sample_id}.jpg",
            mask_path=f"masks/{job.split}/{job.sample_id}.png",
            note_quad=[], base_sample_id="negative", base_dataset="negative",
            seed=list(job.seed), damage_params={"neg_types": neg_types}, scene_params={},
            class_id=-1, class_name="background", bbox_xyxy=[], bbox_xywhn=[],
            yolo_label_path=f"labels/{job.split}/{job.sample_id}.txt", is_negative=True,
        )
    else:
        assert job.base is not None
        v = cfg["verdict"]
        if job.kind == "real_intact":
            photo = (raw_reader or _raw_reader(cfg)).read(job.base)
            img, scene_mask, quad, sparams = render_real(photo, job.base.corners_xy, rng, scfg, cfg["camera"])
            ratio, dtype, subtype, target, dparams = 100.0, "none", "real_intact", None, {}
        else:
            tpl, mask = load_note(job.base)
            flat = make_flat(tpl, mask, damages, rng, cfg["ratio"],
                             dict(job.verdict_weights) if job.verdict_weights else None, v, cfg.raw.get("aging"))
            img, scene_mask, quad, sparams = render_scene(flat.image, flat.remaining, rng, scfg, cfg["camera"],
                                                          backgrounds)
            ratio, dtype, subtype = round(flat.area_ratio, 2), flat.damage_type, flat.damage_subtype
            target, dparams = flat.target_ratio, flat.params

        bbox_xyxy = _mask_to_bbox_xyxy(scene_mask, quad, W, H)
        if job.kind == "synthetic" and float((cfg.raw.get("negatives") or {}).get("distractor_prob", 0.0)) > 0.0:
            img, distractors = add_distractors_around_bill(img, bbox_xyxy, cfg.raw, rng)
            if distractors:
                sparams["distractors"] = distractors
        bbox_xywhn = _bbox_xyxy_to_xywhn(bbox_xyxy, W, H)
        cls_id, cls_name = class_id_and_name(job.base.denomination, job.base.side)

        label = Label(
            sample_id=job.sample_id, split=job.split, denomination=job.base.denomination, side=job.base.side,
            area_ratio=ratio, verdict=verdict_of(ratio, float(v["full_min"]), float(v["half_min"])),
            damage_type=dtype, damage_subtype=subtype,
            target_ratio=None if target is None else round(target, 2),
            image_path=f"images/{job.split}/{job.sample_id}.jpg", mask_path=f"masks/{job.split}/{job.sample_id}.png",
            note_quad=[[round(float(x), 2), round(float(y), 2)] for x, y in quad],
            base_sample_id=job.base.sample_id, base_dataset=job.base.dataset, seed=list(job.seed),
            damage_params=dparams, scene_params=sparams,
            class_id=cls_id, class_name=cls_name, bbox_xyxy=bbox_xyxy, bbox_xywhn=bbox_xywhn,
            yolo_label_path=f"labels/{job.split}/{job.sample_id}.txt", is_negative=False,
        )

    if out_dir is not None:
        q = int(rng.integers(cfg["output"]["jpeg_quality"][0], cfg["output"]["jpeg_quality"][1] + 1))
        label.scene_params["jpeg_quality"] = q
        writer.save_sample(out_dir, label, img, scene_mask, q)
    return label.to_dict(), img, scene_mask


def _run_job(job: Job) -> dict:
    try:
        return generate(job, _W["cfg"], _W["damages"], _W["backgrounds"], _W["out"])[0]
    except Exception as e:  # noqa: BLE001 - 한 장 실패로 전체를 멈추지 않음
        return {"sample_id": job.sample_id, "error": f"{type(e).__name__}: {e}"}


def _summary(labels: list[dict], errors: list[dict], n_bases: int, backgrounds: int, elapsed: float) -> dict:
    pos = [lab for lab in labels if not lab.get("is_negative")]
    neg = [lab for lab in labels if lab.get("is_negative")]
    bins = Counter()
    for lab in pos:
        r = lab["area_ratio"]
        bins["100" if r >= 99.995 else f"{int(r // 10) * 10:02d}-{int(r // 10) * 10 + 9}"] += 1
    return {
        "samples": len(labels),
        "positive_samples": len(pos),
        "negative_samples": len(neg),
        "errors": len(errors),
        "bases": n_bases,
        "photo_backgrounds": backgrounds,
        "by_split": dict(Counter(lab["split"] for lab in labels)),
        "by_group": dict(sorted(Counter(f"{lab['denomination']}_{lab['side']}" for lab in pos).items())),
        "by_verdict": dict(Counter(lab["verdict"] for lab in pos)),
        "by_damage_type": dict(Counter(lab["damage_type"] for lab in pos)),
        "by_damage_subtype": dict(sorted(Counter(lab["damage_subtype"] for lab in pos).items())),
        "by_negative_subtype": dict(sorted(Counter(lab["damage_subtype"] for lab in neg).items())),
        "verdict_by_split": {s: dict(Counter(lab["verdict"] for lab in pos if lab["split"] == s)) for s in SPLITS},
        "ratio_hist": dict(sorted(bins.items())),
        "target_abs_err_max": round(max((abs(lab["area_ratio"] - lab["target_ratio"]) for lab in pos
                                         if lab["target_ratio"] is not None), default=0.0), 3),
        "error_examples": errors[:10],
        "elapsed_sec": round(elapsed, 1),
    }


def run(cfg: Config, workers: int = 0, fraction: float = 1.0, overwrite: bool = False) -> dict:
    t0 = time.time()
    bases = load_bases(cfg.input_dir, bool(cfg["input"].get("include_quarantine", False)))
    pos_jobs = plan_jobs(cfg, bases, fraction)
    neg_jobs = plan_negative_jobs(cfg, pos_jobs)
    jobs = pos_jobs + neg_jobs
    out_dir = cfg.output_dir
    writer.prepare_output(out_dir, overwrite)
    backgrounds = list_backgrounds(cfg.backgrounds_dir)
    log.info("원본 %d장, 생성 %d장(양성 %d, 네거티브 %d), 배경 사진 %d장 → %s",
             len(bases), len(jobs), len(pos_jobs), len(neg_jobs), len(backgrounds), out_dir)

    workers = workers or max(1, (mp.cpu_count() or 2) - 1)
    labels, errors = [], []
    if workers == 1:
        _init_worker(cfg, out_dir)
        for i, job in enumerate(jobs, 1):
            res = _run_job(job)
            (errors if "error" in res else labels).append(res)
            if i % 1000 == 0 or i == len(jobs):
                log.info("%d / %d (오류 %d)", i, len(jobs), len(errors))
    else:
        with mp.get_context("spawn").Pool(workers, initializer=_init_worker, initargs=(cfg, out_dir)) as pool:
            for i, res in enumerate(pool.imap_unordered(_run_job, jobs, chunksize=16), 1):
                (errors if "error" in res else labels).append(res)
                if i % 1000 == 0 or i == len(jobs):
                    log.info("%d / %d (오류 %d)", i, len(jobs), len(errors))
    for e in errors[:10]:
        log.warning("실패 %s: %s", e["sample_id"], e["error"])

    by_split = defaultdict(list)
    for lab in labels:
        by_split[lab["split"]].append(lab)
    for split in SPLITS:
        writer.write_labels(out_dir, split, by_split.get(split, []))
    writer.write_dataset_yaml(out_dir)
    summary = _summary(labels, errors, len(bases), len(backgrounds), time.time() - t0)
    writer.write_summary(out_dir, summary)
    return summary


def preview(cfg: Config, split: str = "train", n: int = 24, cols: int = 4) -> Path:
    """검수용 시트: 장면 + 마스크 윤곽 + 면적비/판정/유형."""
    import json

    from common.image_io import read_image, save_png

    out_dir = cfg.output_dir
    path = out_dir / "labels" / f"{split}.jsonl"
    labels = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not labels:
        raise FileNotFoundError(f"라벨 없음: {path}")
    rng = np.random.default_rng(cfg.seed)
    pick = [labels[i] for i in sorted(rng.choice(len(labels), min(n, len(labels)), replace=False))]
    tiles = []
    colors = {"full": (80, 200, 80), "half": (0, 200, 255), "void": (60, 60, 230), "none": (180, 180, 180)}
    for lab in pick:
        img = read_image(out_dir / lab["image_path"])
        m = read_image(out_dir / lab["mask_path"], cv2.IMREAD_GRAYSCALE)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cs, -1, (255, 0, 255), 1)
        if lab.get("note_quad"):
            cv2.polylines(img, [np.int32(lab["note_quad"])], True, (255, 255, 0), 1)
        if lab.get("is_negative"):
            text = f"NEG {lab['damage_subtype']}"
        else:
            text = f"{lab['denomination']}{lab['side']} {lab['area_ratio']:.1f}% {lab['verdict']} {lab['damage_subtype']}"
        cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1)
        cv2.putText(img, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colors.get(lab["verdict"], (255, 255, 255)), 1)
        tiles.append(cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA))
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    dst = cfg.review_dir / f"damage_preview_{split}.png"
    save_png(dst, sheet)
    return dst
