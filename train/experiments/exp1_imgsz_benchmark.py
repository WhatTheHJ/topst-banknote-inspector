"""실험 1: 1단계 YOLOv8 입력 해상도(416 / 512 / 640)별 속도·정확도·오탐률 비교."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TRAIN_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(TRAIN_ROOT / ".ultralytics"))

if str(TRAIN_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAIN_ROOT))

import torch
from ultralytics import YOLO

from stage1_yolo.benchmark import (
    _evaluate_hard_negatives,
    _load_yaml,
    _model_complexity,
    resolve_train_path,
)


def _save_outputs(rows: list[dict[str, Any]], out_dir: Path) -> None:
    if not rows:
        return

    (out_dir / "exp1_results.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with (out_dir / "exp1_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md = [
        "# 실험 1: 입력 해상도(imgsz) 최적화 비교 결과",
        "",
        "| Model | imgsz | Rel FLOPs | Precision | Recall | mAP50 | mAP50-95 | Infer(ms) | FPS | Neg FP Rate | Size(MB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md.append(
            f"| `{r['model']}` | {r['imgsz']} | {r['rel_flops']:.2f}x | "
            f"{r['precision']:.4f} | {r['recall']:.4f} | {r['map50']:.4f} | **{r['map50_95']:.4f}** | "
            f"{r['infer_ms']:.2f} | {r['fps']:.1f} | {r['neg_fp_rate']*100:.1f}% ({r['neg_fp_count']}/{r['neg_total']}) | "
            f"{r['weights_mb']:.1f} |"
        )
    (out_dir / "exp1_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    sizes = [r["imgsz"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    axes[0].plot(sizes, [r["map50"] for r in rows], marker="o", label="mAP50", color="#4c78a8", linewidth=2)
    axes[0].plot(sizes, [r["map50_95"] for r in rows], marker="s", label="mAP50-95", color="#f58518", linewidth=2)
    axes[0].set_xticks(sizes)
    axes[0].set_xlabel("Input Resolution (imgsz)")
    axes[0].set_ylabel("Score")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_title("Accuracy vs Input Resolution")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    ax_fps = axes[1].twinx()
    l1 = axes[1].plot(sizes, [r["infer_ms"] for r in rows], marker="o", color="#e45756", label="Infer Latency (ms)", linewidth=2)
    l2 = ax_fps.plot(sizes, [r["fps"] for r in rows], marker="^", color="#54a24b", linestyle="--", label="FPS", linewidth=2)
    axes[1].set_xticks(sizes)
    axes[1].set_xlabel("Input Resolution (imgsz)")
    axes[1].set_ylabel("Latency (ms / img)", color="#e45756")
    ax_fps.set_ylabel("Throughput (FPS)", color="#54a24b")
    axes[1].set_title("Speed vs Input Resolution")
    lines = l1 + l2
    axes[1].legend(lines, [ln.get_label() for ln in lines], loc="center right")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "exp1_charts.png", dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="실험 1: YOLOv8 입력 해상도별 비교")
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--data", type=Path, default=Path("data/processed/damaged/dataset.yaml"))
    ap.add_argument("--sizes", type=int, nargs="+", default=[416, 512, 640])
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--fp-conf", type=float, default=0.60)
    ap.add_argument("--out-dir", type=Path, default=Path("runs/experiments/exp1_imgsz"))
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args(argv)

    cfg = _load_yaml(TRAIN_ROOT / "stage1_yolo" / "config.yaml")
    aug = cfg.get("augmentation", {})
    data_yaml = resolve_train_path(args.data)
    out_dir = resolve_train_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = str(args.device)
    if device != "cpu" and not torch.cuda.is_available():
        print("[경고] CUDA 장치를 찾을 수 없어 CPU 모드로 전환합니다.", file=sys.stderr)
        device = "cpu"

    model_stem = Path(args.model).stem
    rows: list[dict[str, Any]] = []

    for sz in sorted(set(args.sizes)):
        run_name = f"{model_stem}_imgsz{sz}"
        run_dir = out_dir / run_name
        best_pt = run_dir / "weights" / "best.pt"
        print(f"\n=== [Exp1] {args.model} @ imgsz={sz} ===")

        t0 = time.monotonic()
        if args.skip_existing and best_pt.exists():
            print(f"[건너뜀] 기존 가중치 사용: {best_pt}")
            train_sec = 0.0
        else:
            model = YOLO(args.model)
            model.train(
                data=str(data_yaml),
                epochs=args.epochs,
                imgsz=sz,
                batch=args.batch,
                device=device,
                workers=args.workers,
                patience=int(cfg.get("patience", 15)),
                optimizer=str(cfg.get("optimizer", "auto")),
                lr0=float(cfg.get("lr0", 0.01)),
                seed=int(cfg.get("seed", 42)),
                fraction=args.fraction,
                project=str(out_dir),
                name=run_name,
                exist_ok=True,
                fliplr=float(aug.get("fliplr", 0.0)),
                flipud=float(aug.get("flipud", 0.0)),
                degrees=float(aug.get("degrees", 15.0)),
                translate=float(aug.get("translate", 0.08)),
                scale=float(aug.get("scale", 0.35)),
                perspective=float(aug.get("perspective", 0.0005)),
                mosaic=float(aug.get("mosaic", 0.5)),
                mixup=float(aug.get("mixup", 0.0)),
                hsv_h=float(aug.get("hsv_h", 0.015)),
                hsv_s=float(aug.get("hsv_s", 0.4)),
                hsv_v=float(aug.get("hsv_v", 0.4)),
            )
            train_sec = time.monotonic() - t0
            if not best_pt.exists():
                best_pt = run_dir / "weights" / "last.pt"

        eval_model = YOLO(str(best_pt))
        test_res = eval_model.val(
            data=str(data_yaml),
            split="test",
            imgsz=sz,
            device=device,
            workers=args.workers,
            project=str(run_dir),
            name="test_eval",
            exist_ok=True,
        )
        rd = getattr(test_res, "results_dict", {}) or {}
        spd = getattr(test_res, "speed", {}) or {}
        infer_ms = float(spd.get("inference", 0.0))
        total_ms = sum(float(spd.get(k, 0.0)) for k in ("preprocess", "inference", "postprocess"))
        fps = (1000.0 / total_ms) if total_ms > 0 else 0.0

        neg_total, neg_fp_cnt, neg_fp_rate = _evaluate_hard_negatives(
            eval_model, data_yaml, imgsz=sz, device=device, conf=args.fp_conf
        )
        params_m, _, size_mb = _model_complexity(eval_model, best_pt)

        rows.append(
            {
                "model": args.model,
                "imgsz": sz,
                "rel_flops": round((sz / 640.0) ** 2, 3),
                "params_m": params_m,
                "weights_mb": size_mb,
                "precision": round(float(rd.get("metrics/precision(B)", 0.0)), 6),
                "recall": round(float(rd.get("metrics/recall(B)", 0.0)), 6),
                "map50": round(float(rd.get("metrics/mAP50(B)", 0.0)), 6),
                "map50_95": round(float(rd.get("metrics/mAP50-95(B)", 0.0)), 6),
                "infer_ms": round(infer_ms, 3),
                "fps": round(fps, 2),
                "neg_total": neg_total,
                "neg_fp_count": neg_fp_cnt,
                "neg_fp_rate": neg_fp_rate,
                "train_time_sec": round(train_sec, 1),
            }
        )
        _save_outputs(rows, out_dir)

    print(f"\n[Exp1 완료] {out_dir / 'exp1_report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
