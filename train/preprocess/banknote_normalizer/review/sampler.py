"""[9] 사람 검수.

review:       권종×면 그룹별로 무작위 샘플을 뽑아 번호 붙인 콘택트 시트와 review.csv 를 만든다.
              시트를 보면서 CSV의 verdict 칸을 ok / reject 로 채운다 (기본값 ok).
apply-review: CSV 결과를 메타데이터와 manifest 의 review 필드에 반영하고, 그룹별 불량률을 보고한다.
              불량률이 높은 그룹은 자동 필터 임계값을 다시 잡아야 한다는 신호.
"""
from __future__ import annotations

import csv
import json
import logging
import random
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from common.image_io import read_image, save_png

from ..config import Config
from ..export import writer

log = logging.getLogger(__name__)
COLS, THUMB_W = 4, 320
REJECT_WORDS = {"reject", "x", "n", "no", "bad", "불량"}


def _thumb(out_dir: Path, meta: dict, idx: int) -> np.ndarray:
    t = read_image(out_dir / meta["template_path"])
    m = read_image(out_dir / meta["mask_path"], cv2.IMREAD_GRAYSCALE)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(t, contours, -1, (0, 0, 255), 2)  # 마스크 경계 확인용
    s = THUMB_W / t.shape[1]
    t = cv2.resize(t, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.rectangle(t, (0, 0), (64, 30), (0, 0, 0), cv2.FILLED)
    cv2.putText(t, str(idx), (6, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
    return t


def _grid(tiles: list[np.ndarray]) -> np.ndarray:
    h = max(t.shape[0] for t in tiles)
    cells = [cv2.copyMakeBorder(t, 4, 4 + h - t.shape[0], 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))
             for t in tiles]
    blank = np.full_like(cells[0], 255)
    while len(cells) % COLS:
        cells.append(blank)
    return np.vstack([np.hstack(cells[i:i + COLS]) for i in range(0, len(cells), COLS)])


def make_review(cfg: Config, per_group: int | None = None) -> Path:
    out_dir = cfg.output_dir
    rcfg = cfg["review"]
    per_group = per_group or int(rcfg["per_group"])
    manifest = writer.read_jsonl(out_dir / writer.MANIFEST)
    groups: dict[str, list[dict]] = defaultdict(list)
    for m in manifest:
        if m.get("review", "pending") == "pending":
            groups[f"{m['denomination']}_{m['side']}"].append(m)

    rng = random.Random(rcfg["seed"])
    batch = cfg.review_dir / f"batch_{datetime.now():%Y%m%d_%H%M%S}"
    batch.mkdir(parents=True, exist_ok=True)
    rows, idx = [], 0
    for g, ms in sorted(groups.items()):
        pick = rng.sample(ms, min(per_group, len(ms)))
        tiles = []
        for m in pick:
            idx += 1
            tiles.append(_thumb(out_dir, m, idx))
            q = m["quality"]
            rows.append({"idx": idx, "sample_id": m["sample_id"], "group": g, "sheet": f"{g}.png",
                         "orientation": m["orientation_status"], "blur_var": round(q["blur_var"], 1),
                         "fill_ratio": round(q["fill_ratio"], 3), "verdict": "ok", "note": ""})
        save_png(batch / f"{g}.png", _grid(tiles))
    with (batch / "review.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    log.info("검수 샘플 %d개 → %s (review.csv 의 verdict 를 ok/reject 로 수정)", len(rows), batch)
    return batch


def apply_review(cfg: Config, csv_path: Path) -> dict:
    out_dir = cfg.output_dir
    with csv_path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    verdicts = {r["sample_id"]: ("rejected" if r["verdict"].strip().lower() in REJECT_WORDS else "approved")
                for r in rows}
    group_of = {r["sample_id"]: r["group"] for r in rows}

    manifest = writer.read_jsonl(out_dir / writer.MANIFEST)
    for m in manifest:
        v = verdicts.get(m["sample_id"])
        if v:
            m["review"] = v
            p = out_dir / m["metadata_path"]
            meta = json.loads(p.read_text(encoding="utf-8"))
            meta["review"] = v
            p.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    writer.write_jsonl(out_dir / writer.MANIFEST, manifest)

    tot, bad = Counter(), Counter()
    for sid, v in verdicts.items():
        tot[group_of[sid]] += 1
        bad[group_of[sid]] += v == "rejected"
    limit = float(cfg["review"]["max_reject_rate"])
    report = {}
    for g in sorted(tot):
        rate = bad[g] / tot[g]
        report[g] = {"reviewed": tot[g], "rejected": bad[g], "reject_rate": round(rate, 3)}
        flag = "  ← 임계값 재조정 권고" if rate > limit else ""
        log.info("%-8s 검수 %3d, 불량 %3d (%.1f%%)%s", g, tot[g], bad[g], rate * 100, flag)
    return report
