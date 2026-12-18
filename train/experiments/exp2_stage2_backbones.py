"""실험 2: 2단계 경량 백본(ResNet18 vs MobileNetV2) 및 입력 크기별 속도·정확도 비교."""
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
import torch

TRAIN_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(TRAIN_ROOT / ".ultralytics"))

if str(TRAIN_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAIN_ROOT))

from stage2_ratio.model import BanknoteRatioNet
from stage2_ratio.train import _load_yaml, main as stage2_train_main, resolve_train_path


def _benchmark_latency(model: BanknoteRatioNet, img_size: int, device: torch.device, runs: int) -> float:
    model = model.to(device).eval()
    x = torch.randn(1, 3, img_size, img_size, device=device, dtype=torch.float32)
    with torch.no_grad():
        for _ in range(10):
            _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(runs):
            _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    return round((dt / runs) * 1000.0, 3)


def _save_outputs(rows: list[dict[str, Any]], out_dir: Path) -> None:
    if not rows:
        return

    (out_dir / "exp2_results.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with (out_dir / "exp2_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md = [
        "# 실험 2: 2단계 백본 및 해상도 경량화 비교 결과",
        "",
        "| Spec | Params(M) | Size(MB) | Test MAE | Test RMSE | Within 5% | Grade Acc | CPU(ms) | GPU(ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md.append(
            f"| `{r['spec']}` | {r['params_m']:.2f} | {r['weights_mb']:.1f} | "
            f"**{r['test_mae']:.4f}** | {r['test_rmse']:.4f} | {r['test_within_5pct']*100:.1f}% | "
            f"**{r['test_grade_acc']*100:.1f}%** | {r['cpu_ms']:.2f} | {r['gpu_ms']:.2f} |"
        )
    (out_dir / "exp2_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    names = [r["spec"] for r in rows]
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))

    axes[0].scatter([r["cpu_ms"] for r in rows], [r["test_mae"] for r in rows], s=95, color="#e45756")
    for r in rows:
        axes[0].annotate(r["spec"], (r["cpu_ms"], r["test_mae"]), textcoords="offset points", xytext=(5, 4), fontsize=8)
    axes[0].set_xlabel("CPU Latency (ms / ROI)")
    axes[0].set_ylabel("Test MAE (Lower=Better)")
    axes[0].set_title("Speed vs Ratio Error")
    axes[0].grid(alpha=0.3)

    axes[1].bar(x, [r["test_grade_acc"] * 100.0 for r in rows], color="#54a24b")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=22, ha="right")
    axes[1].set_ylim(0.0, 105.0)
    axes[1].set_ylabel("Grade Accuracy (%)")
    axes[1].set_title("Refund Grade Accuracy (Test)")
    axes[1].grid(axis="y", alpha=0.3)

    axes[2].bar(x, [r["weights_mb"] for r in rows], color="#4c78a8")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(names, rotation=22, ha="right")
    axes[2].set_ylabel("Checkpoint Size (MB)")
    axes[2].set_title("Model Size")
    axes[2].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "exp2_charts.png", dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="실험 2: 2단계 백본·해상도 경량화 비교")
    ap.add_argument(
        "--specs",
        nargs="+",
        default=["resnet18:256", "resnet18:192", "mobilenet_v2:256", "mobilenet_v2:224", "mobilenet_v2:192"],
        help="backbone:img_size 목록",
    )
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.0003)
    ap.add_argument("--device", default="0")
    ap.add_argument("--limit", type=int, help="샘플 수 제한 (스모크 테스트용)")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=Path("runs/experiments/exp2_stage2_backbones"))
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args(argv)

    base_cfg_path = TRAIN_ROOT / "stage2_ratio" / "config.yaml"
    base_cfg = _load_yaml(base_cfg_path)
    out_dir = resolve_train_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for spec in args.specs:
        backbone, sz_str = spec.split(":")
        img_size = int(sz_str)
        run_name = f"{backbone}_{img_size}"
        run_dir = out_dir / run_name
        best_pt = run_dir / "weights" / "best.pt"
        info_json = run_dir / "model_info.json"

        print(f"\n=== [Exp2] {spec} ===")
        if args.skip_existing and best_pt.exists() and info_json.exists():
            print(f"[건너뜀] 기존 결과 사용: {run_dir}")
        else:
            tmp_cfg = dict(base_cfg)
            tmp_cfg["project"] = out_dir.as_posix()
            tmp_cfg["name"] = run_name
            tmp_cfg["backbone"] = backbone
            tmp_cfg["img_size"] = img_size
            tmp_cfg["epochs"] = args.epochs
            tmp_cfg["batch_size"] = args.batch_size
            tmp_cfg["lr"] = args.lr
            tmp_cfg["device"] = args.device
            tmp_cfg["pretrained"] = not args.no_pretrained

            tmp_cfg_path = out_dir / f"_cfg_{run_name}.yaml"
            tmp_cfg_path.write_text(json.dumps(tmp_cfg, ensure_ascii=False, indent=2), encoding="utf-8")
            train_argv = ["--config", str(tmp_cfg_path)]
            if args.no_pretrained:
                train_argv.append("--no-pretrained")
            if args.limit:
                train_argv.extend(["--limit", str(args.limit)])
            stage2_train_main(train_argv)
            tmp_cfg_path.unlink(missing_ok=True)

        info = json.loads(info_json.read_text(encoding="utf-8"))
        test_m = info["metrics"].get("test") or info["metrics"]["val"]

        ckpt = torch.load(best_pt, map_location="cpu", weights_only=False)
        net = BanknoteRatioNet(backbone=backbone, pretrained=False)
        net.load_state_dict(ckpt["state_dict"])
        params_m = round(sum(p.numel() for p in net.parameters()) / 1e6, 3)
        size_mb = round(best_pt.stat().st_size / (1024 * 1024), 2)
        cpu_ms = _benchmark_latency(net, img_size, torch.device("cpu"), runs=40)
        gpu_ms = (
            _benchmark_latency(net, img_size, torch.device("cuda:0"), runs=100)
            if torch.cuda.is_available()
            else 0.0
        )

        rows.append(
            {
                "spec": spec,
                "backbone": backbone,
                "img_size": img_size,
                "params_m": params_m,
                "weights_mb": size_mb,
                "test_mae": float(test_m["mae"]),
                "test_rmse": float(test_m["rmse"]),
                "test_within_5pct": float(test_m["within_5pct"]),
                "test_grade_acc": float(test_m["grade_acc_from_ratio"]),
                "cpu_ms": cpu_ms,
                "gpu_ms": gpu_ms,
            }
        )
        _save_outputs(rows, out_dir)

    print(f"\n[Exp2 완료] {out_dir / 'exp2_report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
