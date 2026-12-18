"""1단계(YOLOv8 권종·위치) + 2단계(잔존 비율·환불 등급) 통합 추론 및 시각화 스크립트."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np

TRAIN_ROOT = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(TRAIN_ROOT / ".ultralytics"))

if str(TRAIN_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAIN_ROOT))

import torch
from ultralytics import YOLO

from stage1_yolo.predict import _collect_valid_images, _save_jpg, resolve_train_path
from stage2_ratio.dataset import GRADE_NAMES, crop_and_letterbox, preprocess_rgb_to_tensor
from stage2_ratio.model import BanknoteRatioNet, refund_decision

GRADE_COLORS: dict[str, tuple[int, int, int]] = {
    "full": (60, 210, 80),
    "half": (0, 180, 255),
    "void": (60, 60, 235),
}


def _parse_denomination(class_name: str) -> int:
    head = class_name.split("_")[0]
    return int(head) if head.isdigit() else 0


def _draw_e2e_boxes(img_bgr: np.ndarray, detections: list[dict[str, Any]]) -> np.ndarray:
    vis = img_bgr.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det["xyxy"]]
        grade = det["refund_grade"]
        color = GRADE_COLORS.get(grade, (200, 200, 200))
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        txt = f"{det['class_name']} {det['remaining_ratio']*100:.0f}% {grade.upper()} ({det['refund_amount_krw']}W)"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        ty = max(th + 6, y1)
        cv2.rectangle(vis, (x1, ty - th - 6), (min(vis.shape[1], x1 + tw + 8), ty), color, -1)
        cv2.putText(vis, txt, (x1 + 4, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (15, 15, 15), 1, cv2.LINE_AA)
    return vis


def _build_e2e_grid(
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

    for idx, (fname, plotted, dets) in enumerate(shown):
        r = idx // cols
        c = idx % cols
        thumb = cv2.resize(plotted, (cell_w, cell_h), interpolation=cv2.INTER_AREA)

        if dets:
            top = max(dets, key=lambda d: d["det_conf"])
            pred_txt = f"{top['class_name']} {top['remaining_ratio']*100:.0f}% {top['refund_grade'].upper()}"
            hdr_color = GRADE_COLORS.get(top["refund_grade"], (200, 200, 200))
        else:
            pred_txt = "NO DETECT"
            hdr_color = (70, 80, 240)

        cv2.rectangle(thumb, (0, 0), (cell_w, 26), (18, 18, 18), -1)
        short_name = fname if len(fname) <= 18 else fname[:15] + "..."
        cv2.putText(thumb, short_name, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1, cv2.LINE_AA)
        cv2.putText(thumb, pred_txt, (140, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, hdr_color, 1, cv2.LINE_AA)
        canvas[r * cell_h : (r + 1) * cell_h, c * cell_w : (c + 1) * cell_w] = thumb

    _save_jpg(grid_path, canvas, quality=92)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="1단계(YOLOv8) + 2단계(잔존 비율·환불) 통합 추론")
    ap.add_argument(
        "--stage1-weights",
        type=Path,
        default=Path("runs/stage1_yolo/yolov8n_banknote_v1/weights/best.pt"),
    )
    ap.add_argument(
        "--stage2-weights",
        type=Path,
        default=Path("runs/stage2_ratio/resnet18_ratio_v1/weights/best.pt"),
    )
    ap.add_argument("--source", type=Path, required=True, help="추론할 이미지 또는 폴더")
    ap.add_argument("--out-dir", type=Path, default=Path("runs/e2e_infer"))
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--max-images", type=int, default=16)
    ap.add_argument("--balanced", action="store_true")
    ap.add_argument("--grid-name", default="e2e_pred_grid.jpg")
    args = ap.parse_args(argv)

    w1 = resolve_train_path(args.stage1_weights)
    w2 = resolve_train_path(args.stage2_weights)
    if not w1.exists():
        raise FileNotFoundError(f"1단계 가중치가 없습니다: {w1}")
    if not w2.exists():
        raise FileNotFoundError(f"2단계 가중치가 없습니다: {w2}")

    source = resolve_train_path(args.source)
    out_dir = resolve_train_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dev_str = str(args.device)
    if dev_str != "cpu" and torch.cuda.is_available():
        torch_dev = torch.device(f"cuda:{dev_str}" if dev_str.isdigit() else dev_str)
        yolo_dev = dev_str
    else:
        if dev_str != "cpu":
            print("[경고] CUDA 장치를 찾을 수 없어 CPU 모드로 전환합니다.", file=sys.stderr)
        torch_dev = torch.device("cpu")
        yolo_dev = "cpu"

    samples = _collect_valid_images(source, max_images=args.max_images, balanced=args.balanced)
    if not samples:
        raise RuntimeError(f"유효한 이미지를 찾지 못했습니다: {source}")

    yolo_model = YOLO(str(w1))
    yolo_names = yolo_model.names

    ckpt = torch.load(w2, map_location=torch_dev, weights_only=False)
    backbone = str(ckpt.get("backbone", "resnet18"))
    roi_size = int(ckpt.get("img_size", 256))
    crop_pad = float(ckpt.get("crop_pad_ratio", 0.08))
    thresholds = ckpt.get("refund_thresholds", {"full_min": 0.75, "half_min": 0.40})
    full_min = float(thresholds.get("full_min", 0.75))
    half_min = float(thresholds.get("half_min", 0.40))

    ratio_model = BanknoteRatioNet(backbone=backbone, pretrained=False).to(torch_dev)
    ratio_model.load_state_dict(ckpt["state_dict"])
    ratio_model.eval()

    records: list[dict[str, Any]] = []
    grid_cells: list[tuple[str, np.ndarray, list[dict[str, Any]]]] = []
    by_grade: Counter[str] = Counter()
    total_refund = 0

    for path, img_bgr in samples:
        res = yolo_model.predict(img_bgr, imgsz=args.imgsz, conf=args.conf, device=yolo_dev, verbose=False)[0]
        dets: list[dict[str, Any]] = []

        if res.boxes is not None and len(res.boxes) > 0:
            xyxys = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)

            for xyxy, cf, cid in zip(xyxys, confs, clss):
                cname = yolo_names[int(cid)] if isinstance(yolo_names, dict) else yolo_names[int(cid)]
                denom = _parse_denomination(str(cname))

                roi_rgb = crop_and_letterbox(
                    img_bgr,
                    xyxy,
                    img_size=roi_size,
                    pad_ratio=crop_pad,
                )
                roi_t = preprocess_rgb_to_tensor(roi_rgb).unsqueeze(0).to(torch_dev)
                with torch.no_grad():
                    out = ratio_model(roi_t)[0]
                rem_ratio = float(out[0].item())
                probs = torch.softmax(out[1:4], dim=0).cpu().numpy()
                grade, refund_krw = refund_decision(denom, rem_ratio, full_min=full_min, half_min=half_min)

                by_grade[grade] += 1
                total_refund += refund_krw
                dets.append(
                    {
                        "class_id": int(cid),
                        "class_name": str(cname),
                        "denomination": denom,
                        "det_conf": round(float(cf), 4),
                        "xyxy": [round(float(v), 1) for v in xyxy],
                        "remaining_ratio": round(rem_ratio, 4),
                        "refund_grade": grade,
                        "refund_amount_krw": refund_krw,
                        "aux_grade_probs": {
                            g: round(float(p), 4) for g, p in zip(GRADE_NAMES, probs)
                        },
                    }
                )

        plotted = _draw_e2e_boxes(img_bgr, dets)
        _save_jpg(out_dir / path.name, plotted, quality=92)
        records.append({"file": path.name, "detections": dets})
        grid_cells.append((path.name, plotted, dets))

    grid_path = out_dir / args.grid_name
    _build_e2e_grid(grid_cells, grid_path)

    summary = {
        "stage1_weights": w1.as_posix(),
        "stage2_weights": w2.as_posix(),
        "source": source.as_posix(),
        "total_images": len(records),
        "total_detections": sum(len(r["detections"]) for r in records),
        "by_refund_grade": dict(sorted(by_grade.items())),
        "total_refund_krw": total_refund,
        "grid_path": grid_path.as_posix(),
        "predictions": records,
    }
    (out_dir / "e2e_predictions.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "total_images": summary["total_images"],
                "total_detections": summary["total_detections"],
                "by_refund_grade": summary["by_refund_grade"],
                "total_refund_krw": summary["total_refund_krw"],
                "grid_path": summary["grid_path"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
