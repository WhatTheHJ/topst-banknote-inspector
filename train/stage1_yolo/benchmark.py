"""여러 YOLO 버전(v5/v8 등) 공정 비교 벤치마크 스크립트."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TRAIN_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(TRAIN_ROOT / ".ultralytics"))

import torch
from ultralytics import YOLO
from ultralytics.utils import YAML as _UltraYAML


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml  # type: ignore
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except ImportError:
        return dict(_UltraYAML.load(path))


def resolve_train_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (TRAIN_ROOT / p).resolve()


def _safe_read_bgr(path: Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _evaluate_hard_negatives(
    model: YOLO,
    data_yaml: Path,
    imgsz: int,
    device: str,
    conf: float,
) -> tuple[int, int, float]:
    info = _load_yaml(data_yaml)
    root = Path(info["path"]) if info.get("path") else data_yaml.parent
    rel_test = info.get("test", "images/test")
    test_dir = (root / rel_test) if not Path(rel_test).is_absolute() else Path(rel_test)
    neg_files = sorted(test_dir.glob("neg_*.jpg"))
    if not neg_files:
        return 0, 0, 0.0

    fp_images = 0
    for p in neg_files:
        img = _safe_read_bgr(p)
        if img is None:
            continue
        res = model.predict(img, imgsz=imgsz, conf=conf, device=device, verbose=False)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            fp_images += 1
    rate = fp_images / len(neg_files)
    return len(neg_files), fp_images, round(rate, 4)


def _model_complexity(model: YOLO, weights_path: Path) -> tuple[float, float, float]:
    n_params = sum(p.numel() for p in model.model.parameters())
    params_m = round(n_params / 1e6, 3)
    gflops = 0.0
    try:
        info_res = model.info(detailed=False, verbose=False)
        if isinstance(info_res, tuple) and len(info_res) >= 4:
            gflops = round(float(info_res[3]), 2)
    except Exception:
        pass
    size_mb = round(weights_path.stat().st_size / (1024 * 1024), 2) if weights_path.exists() else 0.0
    return params_m, gflops, size_mb


def _save_outputs(rows: list[dict[str, Any]], out_dir: Path) -> None:
    if not rows:
        return

    (out_dir / "benchmark_results.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    csv_path = out_dir / "benchmark_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md_lines = [
        "# YOLO 버전별 지폐 검출 비교 실험 결과",
        "",
        "| Model | Params(M) | GFLOPs | Size(MB) | Precision | Recall | mAP50 | mAP50-95 | Infer(ms) | FPS | Neg FP Rate | AI-G NPU |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        if r.get("status") != "ok":
            md_lines.append(f"| `{r['model']}` | - | - | - | - | - | - | - | - | - | - | ERROR: {r.get('error', '')} |")
            continue
        md_lines.append(
            f"| `{r['model']}` | {r['params_m']:.2f} | {r['gflops']:.1f} | {r['weights_mb']:.1f} | "
            f"{r['precision']:.4f} | {r['recall']:.4f} | {r['map50']:.4f} | **{r['map50_95']:.4f}** | "
            f"{r['infer_ms']:.2f} | {r['fps']:.1f} | {r['neg_fp_rate']*100:.1f}% ({r['neg_fp_count']}/{r['neg_total']}) | "
            f"{r['aig_support']} |"
        )
    (out_dir / "benchmark_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    ok_rows = [r for r in rows if r.get("status") == "ok"]
    if not ok_rows:
        return

    names = [Path(r["model"]).stem for r in ok_rows]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # 1) mAP50 vs mAP50-95
    x = np.arange(len(names))
    w = 0.36
    axes[0].bar(x - w / 2, [r["map50"] for r in ok_rows], width=w, label="mAP50", color="#4c78a8")
    axes[0].bar(x + w / 2, [r["map50_95"] for r in ok_rows], width=w, label="mAP50-95", color="#f58518")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=25, ha="right")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_title("Detection Accuracy (Test)")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    # 2) Latency vs mAP50-95 Pareto
    lats = [r["infer_ms"] for r in ok_rows]
    maps = [r["map50_95"] for r in ok_rows]
    axes[1].scatter(lats, maps, s=90, color="#54a24b")
    for nm, lx, my in zip(names, lats, maps):
        axes[1].annotate(nm, (lx, my), textcoords="offset points", xytext=(5, 4), fontsize=8)
    axes[1].set_xlabel("Inference Time (ms / img)")
    axes[1].set_ylabel("mAP50-95")
    axes[1].set_title("Speed vs Accuracy Trade-off")
    axes[1].grid(alpha=0.3)

    # 3) Hard-negative False Positive Rate
    fps_pct = [r["neg_fp_rate"] * 100.0 for r in ok_rows]
    axes[2].bar(x, fps_pct, color="#e45756")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(names, rotation=25, ha="right")
    axes[2].set_ylabel("False Positive Rate (%)")
    axes[2].set_title("Hard-Negative Rejection (Lower=Better)")
    axes[2].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "benchmark_charts.png", dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="YOLO 여러 버전 공정 비교 벤치마크")
    ap.add_argument("--config", type=Path, help="설정 파일 (기본 stage1_yolo/benchmark_config.yaml)")
    ap.add_argument("--models", nargs="+", help="비교할 모델 목록 덮어쓰기 (예: yolov5nu.pt yolov8n.pt)")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--imgsz", type=int)
    ap.add_argument("--device")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--fraction", type=float)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--skip-existing", action="store_true", help="이미 best.pt가 있는 모델은 재학습 생략하고 평가만 수행")
    args = ap.parse_args(argv)

    cfg_path = args.config or Path(__file__).resolve().parent / "benchmark_config.yaml"
    cfg = _load_yaml(cfg_path)

    data_yaml = resolve_train_path(cfg["data"])
    out_dir = resolve_train_path(args.out_dir or cfg.get("out_dir", "runs/stage1_benchmark"))
    out_dir.mkdir(parents=True, exist_ok=True)

    models_list: list[str] = list(args.models or cfg["models"])
    epochs = int(args.epochs if args.epochs is not None else cfg["epochs"])
    batch = int(args.batch if args.batch is not None else cfg["batch"])
    imgsz = int(args.imgsz if args.imgsz is not None else cfg["imgsz"])
    workers = int(args.workers if args.workers is not None else cfg.get("workers", 2))
    fraction = float(args.fraction if args.fraction is not None else cfg.get("fraction", 1.0))
    fp_conf = float(cfg.get("fp_eval_conf", 0.60))

    device = str(args.device if args.device is not None else cfg.get("device", "0"))
    if device != "cpu" and not torch.cuda.is_available():
        print("[경고] CUDA 장치를 찾을 수 없어 CPU 모드로 전환합니다.", file=sys.stderr)
        device = "cpu"

    aug = cfg.get("augmentation", {})
    results: list[dict[str, Any]] = []

    for model_spec in models_list:
        run_name = Path(model_spec).stem
        run_dir = out_dir / run_name
        best_pt = run_dir / "weights" / "best.pt"

        print(f"\n==================== [{model_spec}] ====================")
        try:
            t0 = time.monotonic()
            if args.skip_existing and best_pt.exists():
                print(f"[건너뜀] 기존 가중치 사용: {best_pt}")
                train_sec = 0.0
            else:
                model = YOLO(model_spec)
                model.train(
                    data=str(data_yaml),
                    epochs=epochs,
                    imgsz=imgsz,
                    batch=batch,
                    device=device,
                    workers=workers,
                    patience=int(cfg.get("patience", 15)),
                    optimizer=str(cfg.get("optimizer", "auto")),
                    lr0=float(cfg.get("lr0", 0.01)),
                    seed=int(cfg.get("seed", 42)),
                    fraction=fraction,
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
                imgsz=imgsz,
                device=device,
                workers=workers,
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
                eval_model, data_yaml, imgsz=imgsz, device=device, conf=fp_conf
            )
            params_m, gflops, size_mb = _model_complexity(eval_model, best_pt)
            aig_support = (
                "Official (EnlightSDK)"
                if ("yolov8" in run_name.lower() or "yolov5" in run_name.lower())
                else "Custom/Unsupported"
            )

            results.append(
                {
                    "model": model_spec,
                    "status": "ok",
                    "params_m": params_m,
                    "gflops": gflops,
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
                    "aig_support": aig_support,
                    "error": "",
                }
            )
        except Exception as exc:
            print(f"[오류] {model_spec} 벤치마크 실패: {exc}", file=sys.stderr)
            results.append(
                {
                    "model": model_spec,
                    "status": "error",
                    "params_m": 0.0,
                    "gflops": 0.0,
                    "weights_mb": 0.0,
                    "precision": 0.0,
                    "recall": 0.0,
                    "map50": 0.0,
                    "map50_95": 0.0,
                    "infer_ms": 0.0,
                    "fps": 0.0,
                    "neg_total": 0,
                    "neg_fp_count": 0,
                    "neg_fp_rate": 0.0,
                    "train_time_sec": 0.0,
                    "aig_support": "N/A",
                    "error": str(exc),
                }
            )

        _save_outputs(results, out_dir)

    print(f"\n[벤치마크 완료] 결과 저장 위치: {out_dir}")
    print(f"  - 표(Markdown): {out_dir / 'benchmark_report.md'}")
    print(f"  - 그래프(PNG):  {out_dir / 'benchmark_charts.png'}")
    print(f"  - 수치(CSV):    {out_dir / 'benchmark_results.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
