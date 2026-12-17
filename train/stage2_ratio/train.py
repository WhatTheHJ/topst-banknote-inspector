"""2단계 잔존 비율 추정 · 환불 등급 판정 학습 스크립트 (train/ 에서 실행: python stage2_ratio/train.py)."""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

TRAIN_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(TRAIN_ROOT / ".ultralytics"))

if str(TRAIN_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAIN_ROOT))

from stage2_ratio.dataset import (
    GRADE_NAMES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    BanknoteRatioDataset,
    load_manifest_split,
)
from stage2_ratio.model import BanknoteRatioNet, refund_decision


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml  # type: ignore
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except ImportError:
        from ultralytics.utils import YAML as _UltraYAML
        return dict(_UltraYAML.load(path))


def resolve_train_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (TRAIN_ROOT / p).resolve()


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _compute_loss(
    out: torch.Tensor,
    target_ratio: torch.Tensor,
    target_grade: torch.Tensor,
    loss_cfg: dict[str, Any],
    full_min: float,
    half_min: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pred_ratio = out[:, 0]
    grade_logits = out[:, 1:4]

    per_sample = F.smooth_l1_loss(
        pred_ratio,
        target_ratio,
        beta=float(loss_cfg.get("huber_beta", 0.05)),
        reduction="none",
    )
    margin = float(loss_cfg.get("boundary_margin", 0.08))
    boost = float(loss_cfg.get("boundary_boost", 1.5))
    near_boundary = (
        (torch.abs(target_ratio - half_min) <= margin)
        | (torch.abs(target_ratio - full_min) <= margin)
    )
    weights = torch.where(near_boundary, torch.full_like(per_sample, boost), torch.ones_like(per_sample))
    ratio_loss = (per_sample * weights).mean()

    ce_loss = F.cross_entropy(grade_logits, target_grade)
    total = float(loss_cfg.get("ratio_weight", 1.0)) * ratio_loss + float(loss_cfg.get("grade_weight", 0.35)) * ce_loss
    return total, ratio_loss.detach(), ce_loss.detach()


@torch.no_grad()
def evaluate(
    model: BanknoteRatioNet,
    loader: DataLoader,
    device: torch.device,
    loss_cfg: dict[str, Any],
    full_min: float,
    half_min: float,
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    n_samples = 0
    pred_ratios: list[np.ndarray] = []
    true_ratios: list[np.ndarray] = []
    pred_head_grades: list[np.ndarray] = []
    true_grades: list[np.ndarray] = []

    for x, r, g, _ in loader:
        x = x.to(device, non_blocking=True)
        r = r.to(device, non_blocking=True)
        g = g.to(device, non_blocking=True)
        out = model(x)
        loss, _, _ = _compute_loss(out, r, g, loss_cfg, full_min, half_min)
        bs = x.size(0)
        total_loss += float(loss.item()) * bs
        n_samples += bs
        pred_ratios.append(out[:, 0].cpu().numpy())
        true_ratios.append(r.cpu().numpy())
        pred_head_grades.append(out[:, 1:4].argmax(dim=1).cpu().numpy())
        true_grades.append(g.cpu().numpy())

    pr = np.concatenate(pred_ratios)
    tr = np.concatenate(true_ratios)
    ph = np.concatenate(pred_head_grades)
    tg = np.concatenate(true_grades)

    abs_err = np.abs(pr - tr)
    mae = float(abs_err.mean())
    rmse = float(np.sqrt(np.mean((pr - tr) ** 2)))
    within_5pct = float(np.mean(abs_err <= 0.05))
    within_10pct = float(np.mean(abs_err <= 0.10))

    grade_map = {"void": 0, "invalid": 0, "half": 1, "full": 2}
    pr_grades = np.array([grade_map[refund_decision(1000, float(v), full_min, half_min)[0]] for v in pr])
    grade_acc_ratio = float(np.mean(pr_grades == tg))
    grade_acc_head = float(np.mean(ph == tg))

    conf_mat = np.zeros((3, 3), dtype=int)
    for t_val, p_val in zip(tg, pr_grades):
        conf_mat[int(t_val), int(p_val)] += 1

    return {
        "loss": round(total_loss / max(n_samples, 1), 6),
        "mae": round(mae, 6),
        "rmse": round(rmse, 6),
        "within_5pct": round(within_5pct, 4),
        "within_10pct": round(within_10pct, 4),
        "grade_acc_from_ratio": round(grade_acc_ratio, 4),
        "grade_acc_from_head": round(grade_acc_head, 4),
        "confusion_matrix_ratio": conf_mat.tolist(),
    }


def _plot_history(history: list[dict[str, Any]], out_png: Path) -> None:
    if not history:
        return
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))

    axes[0].plot(epochs, [h["train_loss"] for h in history], label="train_loss")
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="val_loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [h["val_mae"] for h in history], color="tab:orange", label="val_MAE")
    axes[1].plot(epochs, [h["val_rmse"] for h in history], color="tab:red", label="val_RMSE")
    axes[1].set_title("Remaining Ratio Error")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(epochs, [h["val_grade_acc_ratio"] for h in history], color="tab:green", label="from_ratio")
    axes[2].plot(epochs, [h["val_grade_acc_head"] for h in history], color="tab:blue", linestyle="--", label="from_head")
    axes[2].set_title("Refund Grade Accuracy")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylim(0.0, 1.05)
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="2단계 지폐 잔존 비율 추정 학습")
    ap.add_argument("--config", type=Path, help="설정 파일 (기본 stage2_ratio/config.yaml)")
    ap.add_argument("--backbone", choices=["resnet18", "resnet34", "mobilenet_v2"])
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--img-size", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--device")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--name")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--limit", type=int, help="학습/검증 샘플 수 제한 (스모크 테스트용)")
    ap.add_argument("--skip-test", action="store_true")
    args = ap.parse_args(argv)

    cfg_path = args.config or Path(__file__).resolve().parent / "config.yaml"
    cfg = _load_yaml(cfg_path)

    seed = int(cfg.get("seed", 42))
    _seed_everything(seed)

    data_dir = resolve_train_path(cfg["data_dir"])
    manifest_path = resolve_train_path(cfg.get("manifest") or cfg["data_dir"])
    backbone = str(args.backbone or cfg.get("backbone", "resnet18"))
    pretrained = False if args.no_pretrained else bool(cfg.get("pretrained", True))
    img_size = int(args.img_size if args.img_size is not None else cfg.get("img_size", 256))
    crop_pad = float(cfg.get("crop_pad_ratio", 0.08))
    jitter_ratio = float(cfg.get("bbox_jitter_ratio", 0.06))
    loose_prob = float(cfg.get("loose_box_prob", 0.20))

    epochs = int(args.epochs if args.epochs is not None else cfg.get("epochs", 40))
    batch_size = int(args.batch_size if args.batch_size is not None else cfg.get("batch_size", 32))
    lr = float(args.lr if args.lr is not None else cfg.get("lr", 3e-4))
    wd = float(cfg.get("weight_decay", 1e-4))
    workers = int(args.workers if args.workers is not None else cfg.get("workers", 0))
    name = str(args.name or cfg.get("name", "resnet18_ratio_v1"))

    th_cfg = cfg.get("refund_thresholds", {})
    full_min = float(th_cfg.get("full_min", 0.75))
    half_min = float(th_cfg.get("half_min", 0.40))
    loss_cfg = cfg.get("loss", {})

    dev_str = str(args.device if args.device is not None else cfg.get("device", "0"))
    if dev_str != "cpu" and torch.cuda.is_available():
        device = torch.device(f"cuda:{dev_str}" if dev_str.isdigit() else dev_str)
    else:
        if dev_str != "cpu":
            print("[경고] CUDA 장치를 찾을 수 없어 CPU 모드로 전환합니다.", file=sys.stderr)
        device = torch.device("cpu")
    use_amp = device.type == "cuda"

    train_rows = load_manifest_split(manifest_path, "train", limit=args.limit, seed=seed)
    val_limit = max(32, args.limit // 4) if args.limit else None
    val_rows = load_manifest_split(manifest_path, "val", limit=val_limit, seed=seed)
    test_rows = [] if args.skip_test else load_manifest_split(manifest_path, "test", limit=val_limit, seed=seed)

    if not train_rows or not val_rows:
        raise RuntimeError(f"train({len(train_rows)}) 또는 val({len(val_rows)}) 데이터가 비어 있습니다.")

    train_ds = BanknoteRatioDataset(
        data_dir,
        train_rows,
        img_size=img_size,
        crop_pad_ratio=crop_pad,
        bbox_jitter_ratio=jitter_ratio,
        loose_box_prob=loose_prob,
        is_train=True,
        seed=seed,
    )
    val_ds = BanknoteRatioDataset(
        data_dir,
        val_rows,
        img_size=img_size,
        crop_pad_ratio=crop_pad,
        is_train=False,
        seed=seed,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=use_amp,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=use_amp,
    )

    save_dir = resolve_train_path(cfg["project"]) / name
    weights_dir = save_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    model = BanknoteRatioNet(backbone=backbone, pretrained=pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_mae = float("inf")
    best_pt = weights_dir / "best.pt"
    last_pt = weights_dir / "last.pt"
    history: list[dict[str, Any]] = []

    print(
        f"[시작] Stage 2 학습: backbone={backbone}, pretrained={pretrained}, "
        f"train={len(train_ds)}, val={len(val_ds)}, device={device}, epochs={epochs}"
    )

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        for x, r, g, _ in train_loader:
            x = x.to(device, non_blocking=True)
            r = r.to(device, non_blocking=True)
            g = g.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(x)
                loss, _, _ = _compute_loss(out, r, g, loss_cfg, full_min, half_min)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            bs = x.size(0)
            running_loss += float(loss.item()) * bs
            seen += bs

        scheduler.step()
        train_loss = running_loss / max(seen, 1)
        val_metrics = evaluate(model, val_loader, device, loss_cfg, full_min, half_min)

        row_hist = {
            "epoch": epoch,
            "lr": round(float(optimizer.param_groups[0]["lr"]), 7),
            "train_loss": round(train_loss, 6),
            "val_loss": val_metrics["loss"],
            "val_mae": val_metrics["mae"],
            "val_rmse": val_metrics["rmse"],
            "val_within_5pct": val_metrics["within_5pct"],
            "val_grade_acc_ratio": val_metrics["grade_acc_from_ratio"],
            "val_grade_acc_head": val_metrics["grade_acc_from_head"],
        }
        history.append(row_hist)

        ckpt = {
            "state_dict": model.state_dict(),
            "backbone": backbone,
            "img_size": img_size,
            "crop_pad_ratio": crop_pad,
            "refund_thresholds": {"full_min": full_min, "half_min": half_min},
            "mean": list(IMAGENET_MEAN),
            "std": list(IMAGENET_STD),
            "grade_names": list(GRADE_NAMES),
            "epoch": epoch,
            "val_metrics": val_metrics,
        }
        torch.save(ckpt, last_pt)
        if val_metrics["mae"] < best_mae:
            best_mae = val_metrics["mae"]
            torch.save(ckpt, best_pt)

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | train_loss={train_loss:.4f} | "
            f"val_mae={val_metrics['mae']:.4f} | within_5%={val_metrics['within_5pct']:.3f} | "
            f"grade_acc={val_metrics['grade_acc_from_ratio']:.3f}"
        )

    csv_path = save_dir / "history.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    _plot_history(history, save_dir / "results.png")

    best_ckpt = torch.load(best_pt, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["state_dict"])
    final_metrics: dict[str, Any] = {
        "val": evaluate(model, val_loader, device, loss_cfg, full_min, half_min)
    }
    if test_rows:
        test_ds = BanknoteRatioDataset(
            data_dir,
            test_rows,
            img_size=img_size,
            crop_pad_ratio=crop_pad,
            is_train=False,
            seed=seed,
        )
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=workers)
        final_metrics["test"] = evaluate(model, test_loader, device, loss_cfg, full_min, half_min)

    model_info = {
        "interface": "IF-06",
        "stage": 2,
        "model_version": name,
        "task": "ratio_regression_and_refund_grade",
        "backbone": backbone,
        "input_size": [img_size, img_size],
        "input_color": "RGB",
        "letterbox": True,
        "letterbox_pad_rgb": [114, 114, 114],
        "crop_pad_ratio": crop_pad,
        "normalize": {"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD), "scale": "1/255"},
        "output_schema": ["remaining_ratio", "logit_void", "logit_half", "logit_full"],
        "grade_names": list(GRADE_NAMES),
        "refund_thresholds": {"full_min": full_min, "half_min": half_min},
        "best_weights": best_pt.resolve().as_posix(),
        "metrics": final_metrics,
    }
    info_path = save_dir / "model_info.json"
    info_path.write_text(json.dumps(model_info, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n[완료] 2단계 가중치: {best_pt}")
    print(f"[완료] IF-06 메타정보: {info_path}")
    print(json.dumps(final_metrics, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
