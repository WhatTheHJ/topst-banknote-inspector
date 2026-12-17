"""1단계 YOLOv8 추론 결과 시각화 스크립트 (단일 이미지 또는 폴더 대상)."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

TRAIN_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(TRAIN_ROOT / ".ultralytics"))

import torch
from ultralytics import YOLO

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def resolve_train_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (TRAIN_ROOT / p).resolve()


def _safe_read_bgr(path: Path) -> np.ndarray | None:
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            return None
        return img
    except Exception:
        return None


def _save_jpg(path: Path, img: np.ndarray, quality: int = 92) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise IOError(f"JPG 인코딩 실패: {path}")
    path.write_bytes(buf.tobytes())


def _group_key(path: Path) -> tuple[int, str] | str:
    parts = path.stem.split("_")
    if len(parts) >= 2 and parts[0].isdigit() and parts[1] in ("F", "B"):
        return (int(parts[0]), parts[1])
    return path.stem[:12]


def _collect_valid_images(source: Path, max_images: int, balanced: bool) -> list[tuple[Path, np.ndarray]]:
    if source.is_file():
        img = _safe_read_bgr(source)
        if img is None:
            raise ValueError(f"이미지를 읽을 수 없습니다: {source}")
        return [(source, img)]

    if not source.is_dir():
        raise FileNotFoundError(f"소스를 찾을 수 없습니다: {source}")

    all_files = sorted(
        p for p in source.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not all_files:
        raise FileNotFoundError(f"이미지 파일이 없습니다: {source}")

    target_n = len(all_files) if max_images <= 0 else min(max_images, len(all_files))
    selected: list[tuple[Path, np.ndarray]] = []
    skipped = 0

    if balanced:
        groups: dict[Any, list[Path]] = defaultdict(list)
        for p in all_files:
            groups[_group_key(p)].append(p)
        group_keys = sorted(groups.keys(), key=lambda x: str(x))
        # 라운드 로빈으로 그룹별 균등 추출 (깨진 이미지 자동 건너뜀)
        idx_per_group = {k: 0 for k in group_keys}
        while len(selected) < target_n:
            progressed = False
            for k in group_keys:
                if len(selected) >= target_n:
                    break
                bucket = groups[k]
                while idx_per_group[k] < len(bucket):
                    cand = bucket[idx_per_group[k]]
                    idx_per_group[k] += 1
                    img = _safe_read_bgr(cand)
                    if img is None:
                        skipped += 1
                        print(f"[경고] 손상된 이미지 건너뜀: {cand.name}", file=sys.stderr)
                        continue
                    selected.append((cand, img))
                    progressed = True
                    break
            if not progressed:
                break
    else:
        for p in all_files:
            if len(selected) >= target_n:
                break
            img = _safe_read_bgr(p)
            if img is None:
                skipped += 1
                print(f"[경고] 손상된 이미지 건너뜀: {p.name}", file=sys.stderr)
                continue
            selected.append((p, img))

    if skipped:
        print(f"[정보] 총 {skipped}개 손상 이미지 건너뜀", file=sys.stderr)
    return selected


def _build_grid(
    cells: list[tuple[str, np.ndarray, list[dict[str, Any]]]],
    grid_path: Path,
) -> None:
    if not cells:
        return
    shown = cells[:16]
    n = len(shown)
    cols = min(4, n)
    rows = math.ceil(n / cols)
    cell_w, cell_h = 320, 240
    canvas = np.full((rows * cell_h, cols * cell_w, 3), 24, dtype=np.uint8)

    for idx, (fname, plotted, boxes) in enumerate(shown):
        r = idx // cols
        c = idx % cols
        thumb = cv2.resize(plotted, (cell_w, cell_h), interpolation=cv2.INTER_AREA)

        if boxes:
            top_box = max(boxes, key=lambda b: b["conf"])
            pred_txt = f"{top_box['class_name']} {top_box['conf']:.2f}"
            if len(boxes) > 1:
                pred_txt += f" (+{len(boxes) - 1})"
            hdr_color = (70, 225, 95)
        else:
            pred_txt = "NO DETECT"
            hdr_color = (70, 80, 240)

        cv2.rectangle(thumb, (0, 0), (cell_w, 26), (18, 18, 18), -1)
        short_name = fname if len(fname) <= 22 else fname[:19] + "..."
        cv2.putText(thumb, short_name, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 220, 220), 1, cv2.LINE_AA)
        cv2.putText(thumb, pred_txt, (165, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.44, hdr_color, 1, cv2.LINE_AA)

        canvas[r * cell_h : (r + 1) * cell_h, c * cell_w : (c + 1) * cell_w] = thumb

    _save_jpg(grid_path, canvas, quality=92)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="1단계 YOLOv8 추론 결과 시각화")
    ap.add_argument(
        "--weights",
        type=Path,
        default=Path("runs/stage1_yolo/yolov8n_banknote_v1/weights/best.pt"),
        help="학습된 가중치 경로 (train/ 기준)",
    )
    ap.add_argument("--source", type=Path, required=True, help="추론할 이미지 또는 폴더 경로")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/stage1_yolo/yolov8n_banknote_v1/predict_out"),
        help="시각화 저장 폴더 (train/ 기준)",
    )
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--max-images", type=int, default=16, help="최대 이미지 수 (0 = 전체)")
    ap.add_argument("--balanced", action="store_true", help="파일명 {권종}_{면}_* 기준 그룹별 균등 샘플링")
    ap.add_argument("--grid-name", default="pred_grid.jpg")
    args = ap.parse_args(argv)

    weights = resolve_train_path(args.weights)
    if not weights.exists():
        raise FileNotFoundError(f"가중치 파일이 없습니다: {weights}")
    source = resolve_train_path(args.source)
    out_dir = resolve_train_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = str(args.device)
    if device != "cpu" and not torch.cuda.is_available():
        print("[경고] CUDA 장치를 찾을 수 없어 CPU 모드로 전환합니다.", file=sys.stderr)
        device = "cpu"

    samples = _collect_valid_images(source, max_images=args.max_images, balanced=args.balanced)
    if not samples:
        raise RuntimeError(f"유효한 이미지를 찾지 못했습니다: {source}")

    model = YOLO(str(weights))
    names = model.names

    records: list[dict[str, Any]] = []
    grid_cells: list[tuple[str, np.ndarray, list[dict[str, Any]]]] = []
    by_class: Counter[str] = Counter()
    all_confs: list[float] = []
    detected_count = 0

    for path, img in samples:
        res_list = model.predict(img, imgsz=args.imgsz, conf=args.conf, device=device, verbose=False)
        res = res_list[0]
        plotted = res.plot()

        boxes_out: list[dict[str, Any]] = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxys = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            for xyxy, cf, cid in zip(xyxys, confs, clss):
                cname = names[int(cid)] if isinstance(names, dict) else names[int(cid)]
                boxes_out.append(
                    {
                        "class_id": int(cid),
                        "class_name": str(cname),
                        "conf": round(float(cf), 4),
                        "xyxy": [round(float(v), 1) for v in xyxy],
                    }
                )
                by_class[str(cname)] += 1
                all_confs.append(float(cf))
            detected_count += 1

        _save_jpg(out_dir / path.name, plotted, quality=92)
        records.append({"file": path.name, "boxes": boxes_out})
        grid_cells.append((path.name, plotted, boxes_out))

    grid_path = out_dir / args.grid_name
    _build_grid(grid_cells, grid_path)

    summary = {
        "weights": weights.as_posix(),
        "source": source.as_posix(),
        "total": len(records),
        "detected": detected_count,
        "avg_conf": round(sum(all_confs) / len(all_confs), 4) if all_confs else 0.0,
        "by_class": dict(sorted(by_class.items())),
        "grid_path": grid_path.as_posix(),
        "predictions": records,
    }
    pred_json = out_dir / "predictions.json"
    pred_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "total": summary["total"],
                "detected": summary["detected"],
                "avg_conf": summary["avg_conf"],
                "by_class": summary["by_class"],
                "grid_path": summary["grid_path"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
