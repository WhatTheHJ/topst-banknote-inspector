"""실험 4: 지식 증류(YOLOv8m Teacher -> YOLOv8n Student, Attention Transfer + Detect Logit KD)."""
from __future__ import annotations

import argparse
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
import torch.nn.functional as F

TRAIN_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(TRAIN_ROOT / ".ultralytics"))

if str(TRAIN_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAIN_ROOT))

from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer

from stage1_yolo.benchmark import (
    _evaluate_hard_negatives,
    _load_yaml,
    _model_complexity,
    resolve_train_path,
)


def _spatial_attention_map(feat: torch.Tensor) -> torch.Tensor:
    """(B, C, H, W) -> 채널 방향 제곱 평균 후 L2 정규화한 공간 주의 맵 (B, H*W)."""
    am = feat.float().pow(2).mean(dim=1)
    b = am.shape[0]
    return F.normalize(am.view(b, -1), p=2, dim=1)


def _attach_neck_hooks(model: torch.nn.Module, buf: list[torch.Tensor]) -> list[Any]:
    detect = model.model[-1]
    layer_indices = list(detect.f) if isinstance(detect.f, (list, tuple)) else [int(detect.f)]
    handles = []
    for idx in layer_indices:
        def _hook(_mod: Any, _inp: Any, out: torch.Tensor) -> None:
            buf.append(out)
        handles.append(model.model[int(idx)].register_forward_hook(_hook))
    return handles


class DistillDetectionTrainer(DetectionTrainer):
    """YOLOv8m Teacher 의 P3/P4/P5 Attention Map 및 Detect 분류 로짓을 Student 에 증류하는 트레이너."""

    teacher_path: str = ""
    kd_at_weight: float = 50.0
    kd_cls_weight: float = 0.5
    kd_temp: float = 2.0

    def setup_model(self) -> Any:
        ckpt = super().setup_model()
        t_yolo = YOLO(self.teacher_path)
        self._teacher = t_yolo.model.to(self.device).eval()
        for p in self._teacher.parameters():
            p.requires_grad_(False)

        self._s_feats: list[torch.Tensor] = []
        self._t_feats: list[torch.Tensor] = []
        self._t_handles = _attach_neck_hooks(self._teacher, self._t_feats)
        self._s_handles: list[Any] = []
        self._pre_handle: Any = None
        self._orig_loss = self.model.loss

        trainer_ref = self

        def kd_loss(batch: dict[str, Any], preds: Any = None) -> tuple[torch.Tensor, torch.Tensor]:
            if preds is None:
                trainer_ref._s_feats.clear()
                preds = trainer_ref.model(batch["img"])
            det_loss, loss_items = trainer_ref._orig_loss(batch, preds)

            if not trainer_ref.model.training:
                trainer_ref._s_feats.clear()
                return det_loss, loss_items

            s_feats = list(trainer_ref._s_feats)
            trainer_ref._s_feats.clear()
            trainer_ref._t_feats.clear()

            with torch.no_grad():
                with torch.amp.autocast(device_type=trainer_ref.device.type, enabled=bool(trainer_ref.args.amp)):
                    t_out = trainer_ref._teacher(batch["img"])
            t_feats = list(trainer_ref._t_feats)
            trainer_ref._t_feats.clear()

            at_loss = det_loss.new_zeros(())
            if s_feats and len(s_feats) == len(t_feats):
                for sf, tf in zip(s_feats, t_feats):
                    at_loss = at_loss + F.mse_loss(_spatial_attention_map(sf), _spatial_attention_map(tf))
                at_loss = at_loss / len(s_feats)

            cls_kd = det_loss.new_zeros(())
            t_raw = t_out[1] if isinstance(t_out, tuple) else t_out
            s_raw = preds[1] if isinstance(preds, tuple) else preds
            if isinstance(s_raw, (list, tuple)) and isinstance(t_raw, (list, tuple)) and len(s_raw) == len(t_raw):
                nc = int(trainer_ref.model.nc)
                temp = max(float(trainer_ref.kd_temp), 1.0)
                for sp, tp in zip(s_raw, t_raw):
                    s_cls = sp[:, -nc:, :, :].float() / temp
                    t_cls = tp[:, -nc:, :, :].float() / temp
                    with torch.no_grad():
                        t_prob = torch.sigmoid(tp[:, -nc:, :, :].float())
                        obj_w = t_prob.max(dim=1, keepdim=True).values
                        mask = (obj_w > 0.15).float()
                        denom = mask.sum() * nc + 1e-6
                    scale_kd = F.mse_loss(torch.sigmoid(s_cls), torch.sigmoid(t_cls), reduction="none")
                    cls_kd = cls_kd + (scale_kd * mask).sum() / denom
                cls_kd = cls_kd / len(s_raw)

            total_loss = det_loss + trainer_ref.kd_at_weight * at_loss + trainer_ref.kd_cls_weight * cls_kd
            return total_loss, loss_items

        self._kd_loss = kd_loss
        return ckpt

    def _setup_train(self, *args: Any, **kwargs: Any) -> Any:
        # EMA 복사 이후에 KD 훅을 부착해 ema 모델이 순수 상태를 유지하도록 함
        res = super()._setup_train(*args, **kwargs)
        self._attach_kd()
        return res

    def _attach_kd(self) -> None:
        def _clear_pre(_mod: Any, _inp: Any) -> None:
            self._s_feats.clear()

        self._s_handles = _attach_neck_hooks(self.model, self._s_feats)
        self._pre_handle = self.model.register_forward_pre_hook(_clear_pre)
        self.model.loss = self._kd_loss

    def _detach_kd(self) -> None:
        for h in self._s_handles:
            h.remove()
        self._s_handles.clear()
        if self._pre_handle is not None:
            self._pre_handle.remove()
            self._pre_handle = None
        self.model.loss = self._orig_loss

    def save_model(self) -> Any:
        # 체크포인트 저장 시 순수 YOLOv8 모델만 직렬화되도록 KD 훅/래퍼를 잠시 분리
        self._detach_kd()
        try:
            return super().save_model()
        finally:
            self._attach_kd()


def _save_report(rows: list[dict[str, Any]], out_dir: Path) -> None:
    (out_dir / "exp4_results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    md = [
        "# 실험 4: 지식 증류 (YOLOv8m Teacher → YOLOv8n Student) 결과",
        "",
        "| Role / Model | Params(M) | Size(MB) | Precision | Recall | mAP50 | mAP50-95 | Infer(ms) | FPS | Neg FP Rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md.append(
            f"| `{r['label']}` | {r['params_m']:.2f} | {r['weights_mb']:.1f} | "
            f"{r['precision']:.4f} | {r['recall']:.4f} | {r['map50']:.4f} | **{r['map50_95']:.4f}** | "
            f"{r['infer_ms']:.2f} | {r['fps']:.1f} | {r['neg_fp_rate']*100:.1f}% ({r['neg_fp_count']}/{r['neg_total']}) |"
        )
    (out_dir / "exp4_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    names = [r["label"] for r in rows]
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    axes[0].bar(x, [r["map50_95"] for r in rows], color=["#4c78a8", "#f58518", "#54a24b"][: len(rows)])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=15, ha="right")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_ylabel("mAP50-95")
    axes[0].set_title("Knowledge Distillation Accuracy")
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(x, [r["infer_ms"] for r in rows], color="#e45756")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=15, ha="right")
    axes[1].set_ylabel("Infer Latency (ms)")
    axes[1].set_title("Inference Speed")
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "exp4_charts.png", dpi=150)
    plt.close(fig)


def _eval_model_row(
    label: str,
    weights_path: Path,
    data_yaml: Path,
    imgsz: int,
    device: str,
    workers: int,
    eval_parent: Path,
) -> dict[str, Any]:
    m = YOLO(str(weights_path))
    test_res = m.val(
        data=str(data_yaml),
        split="test",
        imgsz=imgsz,
        device=device,
        workers=workers,
        project=str(eval_parent),
        name=f"eval_{label.replace(' ', '_')}",
        exist_ok=True,
    )
    rd = getattr(test_res, "results_dict", {}) or {}
    spd = getattr(test_res, "speed", {}) or {}
    infer_ms = float(spd.get("inference", 0.0))
    total_ms = sum(float(spd.get(k, 0.0)) for k in ("preprocess", "inference", "postprocess"))
    fps = (1000.0 / total_ms) if total_ms > 0 else 0.0
    neg_total, neg_fp_cnt, neg_fp_rate = _evaluate_hard_negatives(m, data_yaml, imgsz=imgsz, device=device, conf=0.60)
    params_m, _, size_mb = _model_complexity(m, weights_path)
    return {
        "label": label,
        "weights": weights_path.as_posix(),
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
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="실험 4: YOLOv8m → YOLOv8n 지식 증류 학습")
    ap.add_argument("--teacher", type=Path, default=Path("runs/stage1_benchmark/yolov8m/weights/best.pt"))
    ap.add_argument("--student", default="yolov8n.pt")
    ap.add_argument("--baseline", type=Path, default=Path("runs/stage1_benchmark/yolov8n/weights/best.pt"))
    ap.add_argument("--data", type=Path, default=Path("data/processed/damaged/dataset.yaml"))
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--kd-at-weight", type=float, default=50.0)
    ap.add_argument("--kd-cls-weight", type=float, default=0.5)
    ap.add_argument("--kd-temp", type=float, default=2.0)
    ap.add_argument("--out-dir", type=Path, default=Path("runs/experiments/exp4_distill"))
    ap.add_argument("--name", default="yolov8n_kd_from_v8m")
    args = ap.parse_args(argv)

    teacher_pt = resolve_train_path(args.teacher)
    if not teacher_pt.exists():
        raise FileNotFoundError(f"Teacher 가중치가 없습니다: {teacher_pt}")

    data_yaml = resolve_train_path(args.data)
    out_dir = resolve_train_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = _load_yaml(TRAIN_ROOT / "stage1_yolo" / "config.yaml")
    aug = cfg.get("augmentation", {})

    device = str(args.device)
    if device != "cpu" and not torch.cuda.is_available():
        print("[경고] CUDA 장치를 찾을 수 없어 CPU 모드로 전환합니다.", file=sys.stderr)
        device = "cpu"

    DistillDetectionTrainer.teacher_path = str(teacher_pt)
    DistillDetectionTrainer.kd_at_weight = args.kd_at_weight
    DistillDetectionTrainer.kd_cls_weight = args.kd_cls_weight
    DistillDetectionTrainer.kd_temp = args.kd_temp

    overrides = {
        "model": args.student,
        "data": str(data_yaml),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": device,
        "workers": args.workers,
        "patience": int(cfg.get("patience", 15)),
        "optimizer": str(cfg.get("optimizer", "auto")),
        "lr0": float(cfg.get("lr0", 0.01)),
        "seed": int(cfg.get("seed", 42)),
        "fraction": args.fraction,
        "project": str(out_dir),
        "name": args.name,
        "exist_ok": True,
        "fliplr": float(aug.get("fliplr", 0.0)),
        "flipud": float(aug.get("flipud", 0.0)),
        "degrees": float(aug.get("degrees", 15.0)),
        "translate": float(aug.get("translate", 0.08)),
        "scale": float(aug.get("scale", 0.35)),
        "perspective": float(aug.get("perspective", 0.0005)),
        "mosaic": float(aug.get("mosaic", 0.5)),
        "mixup": float(aug.get("mixup", 0.0)),
        "hsv_h": float(aug.get("hsv_h", 0.015)),
        "hsv_s": float(aug.get("hsv_s", 0.4)),
        "hsv_v": float(aug.get("hsv_v", 0.4)),
    }

    t0 = time.monotonic()
    trainer = DistillDetectionTrainer(overrides=overrides)
    trainer.train()
    print(f"[Exp4] 증류 학습 완료 ({time.monotonic() - t0:.1f}s)")

    student_best = Path(trainer.save_dir) / "weights" / "best.pt"
    if not student_best.exists():
        student_best = Path(trainer.save_dir) / "weights" / "last.pt"

    rows: list[dict[str, Any]] = []
    rows.append(_eval_model_row("Teacher (YOLOv8m)", teacher_pt, data_yaml, args.imgsz, device, args.workers, out_dir))
    baseline_pt = resolve_train_path(args.baseline)
    if baseline_pt.exists():
        rows.append(_eval_model_row("Student Baseline (YOLOv8n)", baseline_pt, data_yaml, args.imgsz, device, args.workers, out_dir))
    rows.append(_eval_model_row("Student KD (YOLOv8n)", student_best, data_yaml, args.imgsz, device, args.workers, out_dir))

    _save_report(rows, out_dir)
    print(f"\n[Exp4 완료] {out_dir / 'exp4_report.md'}")
    print((out_dir / "exp4_report.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
