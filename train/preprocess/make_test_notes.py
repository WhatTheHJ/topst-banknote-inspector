"""권종x면 8종마다 전액/반액/무효를 1장씩, 배경 없는 손상 지폐 PNG 24장을 만든다.

실행: cd train/preprocess && python make_test_notes.py
출력: data/test_notes/ (투명 배경 PNG, labels.csv, preview.png)
학습에 쓰지 않은 test split 원본만 쓰고, 손상은 damage_generator 를 그대로 쓴다.
"""
from __future__ import annotations

import csv
import json

import cv2
import numpy as np
from PIL import Image

from common.image_io import save_png
from common.paths import resolve
from damage_generator.compose import fit_threshold
from damage_generator.config import load_config
from damage_generator.damages import build_damages
from damage_generator.loader import assign_split, load_bases, load_note
from damage_generator.schema import CLASS_NAMES_8, verdict_of

OUT = "data/test_notes"
TARGETS = {"full": (80, 92), "half": (46, 69), "void": (22, 34)}   # 판정 경계(75, 40)에서 5%p 이상 떨어뜨림
CAUSES = ("tear", "burn", "corner", "decay", "cut")
PRINT_DPI = 4 * 25.4 * 2   # 템플릿은 4px/mm. 그대로 인쇄하면 실제 지폐의 50% 크기가 된다


def pick_bases(bases, cfg, quality, n):
    """가로세로비가 보존된 km1 의 test split 중 선명한 순서로, 서로 다른 사진 n 장."""
    picked, seen = [], set()
    for b in sorted(bases, key=lambda b: -quality[b.sample_id]["src_px_per_mm"]):
        if b.dataset == "km1" and b.photo_key not in seen and assign_split(b.photo_key, cfg["split"], cfg.seed) == "test":
            seen.add(b.photo_key)
            picked.append(b)
    if len(picked) < n:
        raise ValueError(f"test 원본 부족: {len(picked)}장")
    return picked[:n]


def damaged_note(base, damage, target, cfg, rng):
    """(BGR, 남은 영역, 실제 잔존율 %, 세부 유형)"""
    image, mask = load_note(base)
    note, tol = mask > 0, float(cfg["ratio"]["tolerance"])
    for _ in range(30):   # 모양에 따라 목표 비율이 안 나올 수 있어 다시 뽑는다
        shape = damage.shape(*note.shape, rng)
        remaining, ratio = fit_threshold(shape.field, note, target, tol, min_hole_frac=damage.min_hole_frac)
        if abs(ratio - target) <= tol:
            return damage.render(image, note & ~remaining, rng, shape), remaining, ratio, shape.subtype
    raise RuntimeError(f"목표 비율을 맞추지 못함: {base.sample_id} {damage.name} {target:.1f}%")


def main():
    cfg = load_config()
    damages = {d.name: d for d in build_damages(cfg["damages"], cfg["aging"])}
    bases = load_bases(cfg.input_dir)
    with (cfg.input_dir / "manifest.jsonl").open(encoding="utf-8") as f:
        quality = {r["sample_id"]: r["quality"] for r in map(json.loads, f)}
    out = resolve(OUT)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.png"):
        old.unlink()

    rows, sheet = [], []
    for li, label in enumerate(CLASS_NAMES_8):
        group = [b for b in bases if f"{b.denomination}_{b.side}" == label]
        line = []
        for gi, (grade, base) in enumerate(zip(TARGETS, pick_bases(group, cfg, quality, 3))):
            cause = CAUSES[(li * 3 + gi) % len(CAUSES)]
            rng = np.random.default_rng([cfg.seed, li, gi])
            lo, hi = TARGETS[grade]
            target = rng.uniform(max(lo, damages[cause].min_target + 1), hi)
            bgr, remaining, ratio, subtype = damaged_note(base, damages[cause], target, cfg, rng)
            assert verdict_of(ratio, cfg["verdict"]["full_min"], cfg["verdict"]["half_min"]) == grade
            bgr[~remaining] = 255
            name = f"{label}_{grade}_{ratio:.0f}pct_{cause}.png"
            rgba = np.dstack([bgr[..., ::-1], remaining.astype(np.uint8) * 255])
            Image.fromarray(rgba).save(out / name, dpi=(PRINT_DPI, PRINT_DPI))
            face = base.denomination
            rows.append({"file": name, "label": label, "grade": grade, "area_ratio": round(ratio, 2),
                         "cause": cause, "subtype": subtype, "face_value": face,
                         "refund_amount": {"full": face, "half": face // 2, "void": 0}[grade],
                         "base_sample_id": base.sample_id})
            cell = np.full((330, 640, 3), 128, np.uint8)
            h, w = remaining.shape
            cell[40:40 + h, 12:12 + w][remaining] = bgr[remaining]
            cv2.putText(cell, name[:-4], (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            line.append(cell)
        sheet.append(np.hstack(line))
    with (out / "labels.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    save_png(out / "preview.png", np.vstack(sheet))
    print(f"{len(rows)}장 저장: {out}")


if __name__ == "__main__":
    main()
