"""실험 3: 1·2단계 FP32 vs ONNX INT8 정적 양자화(무작위 보정 vs 균형 보정) 정확도·속도 비교."""
from __future__ import annotations

import argparse
import csv
import inspect
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

TRAIN_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(TRAIN_ROOT / ".ultralytics"))

if str(TRAIN_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAIN_ROOT))

from ultralytics import YOLO

from stage2_ratio.dataset import (
    crop_and_letterbox,
    extract_bbox_xyxy,
    load_manifest_split,
    preprocess_rgb_to_tensor,
    safe_read_bgr,
)
from stage2_ratio.model import BanknoteRatioNet, refund_decision


def resolve_train_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (TRAIN_ROOT / p).resolve()


class _ArrayCalibReader(CalibrationDataReader):
    def __init__(self, input_name: str, tensors: list[np.ndarray]) -> None:
        self._iter = iter({input_name: t} for t in tensors)

    def get_next(self) -> dict[str, np.ndarray] | None:
        return next(self._iter, None)


def _try_pre_process(src_onnx: Path, dst_onnx: Path) -> Path:
    try:
        from onnxruntime.quantization.shape_inference import quant_pre_process
        quant_pre_process(str(src_onnx), str(dst_onnx), skip_symbolic_shape=False)
        return dst_onnx
    except Exception:
        return src_onnx


def _sample_stage2_rois(
    data_dir: Path,
    img_size: int,
    crop_pad: float,
    count: int,
    balanced: bool,
    seed: int = 42,
) -> list[np.ndarray]:
    rows = load_manifest_split(data_dir, "train")
    rng = np.random.default_rng(seed)
    if not balanced:
        idx = rng.choice(len(rows), size=min(count, len(rows)), replace=False)
        chosen = [rows[int(i)] for i in sorted(idx)]
    else:
        buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            buckets[(str(r["refund_grade"]), str(r["class_name"]))].append(r)
        keys = sorted(buckets.keys())
        chosen = []
        per = max(1, count // len(keys))
        for k in keys:
            b = buckets[k]
            step = max(1, len(b) // per)
            chosen.extend(b[::step][:per])
        chosen = chosen[:count]

    out: list[np.ndarray] = []
    for r in chosen:
        img = safe_read_bgr(data_dir / r["image_path"])
        bbox = extract_bbox_xyxy(r, data_dir)
        rgb = crop_and_letterbox(img, bbox, img_size=img_size, pad_ratio=crop_pad)
        t = preprocess_rgb_to_tensor(rgb).numpy()[None, ...].astype(np.float32)
        out.append(t)
    return out


def _eval_stage2_benchmark(
    stage2_weights: Path,
    data_dir: Path,
    out_dir: Path,
    calib_random_n: int,
    calib_balanced_n: int,
    eval_limit: int,
) -> list[dict[str, Any]]:
    ckpt = torch.load(stage2_weights, map_location="cpu", weights_only=False)
    backbone = str(ckpt.get("backbone", "resnet18"))
    img_size = int(ckpt.get("img_size", 256))
    crop_pad = float(ckpt.get("crop_pad_ratio", 0.08))
    th = ckpt.get("refund_thresholds", {"full_min": 0.75, "half_min": 0.40})
    full_min = float(th.get("full_min", 0.75))
    half_min = float(th.get("half_min", 0.40))

    model = BanknoteRatioNet(backbone=backbone, pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    s2_dir = out_dir / "stage2"
    s2_dir.mkdir(parents=True, exist_ok=True)
    fp32_onnx = s2_dir / f"stage2_{backbone}_fp32.onnx"
    dummy = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)
    kw: dict[str, Any] = {
        "opset_version": 13,
        "input_names": ["images"],
        "output_names": ["output"],
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kw["dynamo"] = False
    with torch.no_grad():
        torch.onnx.export(model, dummy, str(fp32_onnx), **kw)
    try:
        import onnxslim
        onnx.save(onnxslim.slim(str(fp32_onnx)), str(fp32_onnx))
    except Exception:
        pass

    prep_onnx = _try_pre_process(fp32_onnx, s2_dir / f"stage2_{backbone}_prep.onnx")
    rand_rois = _sample_stage2_rois(data_dir, img_size, crop_pad, calib_random_n, balanced=False)
    bal_rois = _sample_stage2_rois(data_dir, img_size, crop_pad, calib_balanced_n, balanced=True)

    int8_rand_onnx = s2_dir / f"stage2_{backbone}_int8_random.onnx"
    int8_bal_onnx = s2_dir / f"stage2_{backbone}_int8_balanced.onnx"
    for rois, dst in ((rand_rois, int8_rand_onnx), (bal_rois, int8_bal_onnx)):
        quantize_static(
            model_input=str(prep_onnx),
            model_output=str(dst),
            calibration_data_reader=_ArrayCalibReader("images", rois),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
        )

    test_rows = load_manifest_split(data_dir, "test", limit=eval_limit if eval_limit > 0 else None)
    inputs: list[np.ndarray] = []
    true_ratios: list[float] = []
    true_grades: list[str] = []
    for r in test_rows:
        img = safe_read_bgr(data_dir / r["image_path"])
        bbox = extract_bbox_xyxy(r, data_dir)
        rgb = crop_and_letterbox(img, bbox, img_size=img_size, pad_ratio=crop_pad)
        inputs.append(preprocess_rgb_to_tensor(rgb).numpy()[None, ...].astype(np.float32))
        true_ratios.append(float(r["remaining_ratio"]))
        true_grades.append(str(r["refund_grade"]))

    tr = np.asarray(true_ratios, dtype=np.float32)

    def _run_pt() -> tuple[np.ndarray, float]:
        preds = []
        with torch.no_grad():
            for _ in range(10):
                _ = model(torch.from_numpy(inputs[0]))
            t0 = time.perf_counter()
            for x in inputs:
                preds.append(model(torch.from_numpy(x)).numpy()[0])
            ms = ((time.perf_counter() - t0) / len(inputs)) * 1000.0
        return np.asarray(preds, dtype=np.float32), ms

    def _run_ort(onnx_p: Path) -> tuple[np.ndarray, float]:
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(onnx_p), sess_options=so, providers=["CPUExecutionProvider"])
        for _ in range(10):
            _ = sess.run(["output"], {"images": inputs[0]})
        preds = []
        t0 = time.perf_counter()
        for x in inputs:
            preds.append(sess.run(["output"], {"images": x})[0][0])
        ms = ((time.perf_counter() - t0) / len(inputs)) * 1000.0
        return np.asarray(preds, dtype=np.float32), ms

    pt_preds, pt_ms = _run_pt()
    fp32_ratios = pt_preds[:, 0]

    variants: list[tuple[str, Path, np.ndarray, float]] = [
        ("FP32_PyTorch", stage2_weights, pt_preds, pt_ms),
    ]
    for label, p in (
        ("FP32_ONNX", fp32_onnx),
        (f"INT8_random({len(rand_rois)})", int8_rand_onnx),
        (f"INT8_balanced({len(bal_rois)})", int8_bal_onnx),
    ):
        arr, ms = _run_ort(p)
        variants.append((label, p, arr, ms))

    results: list[dict[str, Any]] = []
    for label, path, arr, ms in variants:
        pr = arr[:, 0]
        abs_err = np.abs(pr - tr)
        pg = [refund_decision(1000, float(v), full_min, half_min)[0] for v in pr]
        grade_acc = float(np.mean([a == b for a, b in zip(pg, true_grades)]))
        results.append(
            {
                "stage": "Stage2_ResNet18",
                "variant": label,
                "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
                "cpu_ms": round(ms, 2),
                "mae": round(float(abs_err.mean()), 5),
                "rmse": round(float(np.sqrt(np.mean((pr - tr) ** 2))), 5),
                "within_5pct": round(float(np.mean(abs_err <= 0.05)), 4),
                "grade_acc": round(grade_acc, 4),
                "ratio_mae_vs_fp32": round(float(np.mean(np.abs(pr - fp32_ratios))), 5),
            }
        )
    return results


def _letterbox_yolo(img_bgr: np.ndarray, imgsz: int) -> tuple[np.ndarray, float, tuple[int, int]]:
    h, w = img_bgr.shape[:2]
    scale = min(imgsz / w, imgsz / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    dw = (imgsz - nw) // 2
    dh = (imgsz - nh) // 2
    canvas[dh : dh + nh, dw : dw + nw] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1))[None, ...]
    return tensor, scale, (dw, dh)


def _decode_yolo_top1(
    raw_out: np.ndarray,
    scale: float,
    pad: tuple[int, int],
    orig_wh: tuple[int, int],
    conf_th: float = 0.60,
    iou_th: float = 0.45,
) -> tuple[int | None, list[float] | None, float]:
    preds = raw_out[0].T
    boxes_xywh = preds[:, :4]
    cls_scores = preds[:, 4:]
    cls_ids = np.argmax(cls_scores, axis=1)
    confs = cls_scores[np.arange(len(cls_ids)), cls_ids]
    keep = confs >= conf_th
    if not np.any(keep):
        return None, None, 0.0

    b = boxes_xywh[keep]
    c = confs[keep]
    ids = cls_ids[keep]
    nms_boxes = np.column_stack([b[:, 0] - b[:, 2] * 0.5, b[:, 1] - b[:, 3] * 0.5, b[:, 2], b[:, 3]]).tolist()
    idxs = cv2.dnn.NMSBoxes(nms_boxes, c.tolist(), conf_th, iou_th)
    if len(idxs) == 0:
        return None, None, 0.0
    best_i = int(np.asarray(idxs).flatten()[0])
    x, y, bw, bh = nms_boxes[best_i]
    dw, dh = pad
    ow, oh = orig_wh
    x1 = float(np.clip((x - dw) / scale, 0, ow))
    y1 = float(np.clip((y - dh) / scale, 0, oh))
    x2 = float(np.clip((x + bw - dw) / scale, 0, ow))
    y2 = float(np.clip((y + bh - dh) / scale, 0, oh))
    return int(ids[best_i]), [x1, y1, x2, y2], float(c[best_i])


def _bbox_iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _sample_stage1_tensors(
    data_dir: Path,
    imgsz: int,
    count: int,
    balanced: bool,
    seed: int = 42,
) -> list[np.ndarray]:
    rows = load_manifest_split(data_dir, "train", include_negatives=True)
    rng = np.random.default_rng(seed)
    if not balanced:
        idx = rng.choice(len(rows), size=min(count, len(rows)), replace=False)
        chosen = [rows[int(i)] for i in sorted(idx)]
    else:
        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            buckets[str(r.get("class_name", "background"))].append(r)
        keys = sorted(buckets.keys())
        chosen = []
        per = max(1, count // len(keys))
        for k in keys:
            b = buckets[k]
            step = max(1, len(b) // per)
            chosen.extend(b[::step][:per])
        chosen = chosen[:count]

    out: list[np.ndarray] = []
    for r in chosen:
        img = safe_read_bgr(data_dir / r["image_path"])
        t, _, _ = _letterbox_yolo(img, imgsz)
        out.append(t)
    return out


def _eval_stage1_benchmark(
    stage1_weights: Path,
    data_dir: Path,
    out_dir: Path,
    imgsz: int,
    calib_random_n: int,
    calib_balanced_n: int,
    eval_limit: int,
) -> list[dict[str, Any]]:
    s1_dir = out_dir / "stage1"
    s1_dir.mkdir(parents=True, exist_ok=True)

    yolo = YOLO(str(stage1_weights))
    exported = Path(
        yolo.export(
            format="onnx",
            imgsz=imgsz,
            opset=13,
            dynamic=False,
            simplify=True,
            half=False,
        )
    )
    fp32_onnx = s1_dir / f"stage1_yolo_imgsz{imgsz}_fp32.onnx"
    fp32_onnx.write_bytes(exported.read_bytes())

    prep_onnx = _try_pre_process(fp32_onnx, s1_dir / f"stage1_yolo_imgsz{imgsz}_prep.onnx")
    rand_ts = _sample_stage1_tensors(data_dir, imgsz, calib_random_n, balanced=False)
    bal_ts = _sample_stage1_tensors(data_dir, imgsz, calib_balanced_n, balanced=True)

    int8_rand_onnx = s1_dir / f"stage1_yolo_imgsz{imgsz}_int8_random.onnx"
    int8_bal_onnx = s1_dir / f"stage1_yolo_imgsz{imgsz}_int8_balanced.onnx"
    for ts, dst in ((rand_ts, int8_rand_onnx), (bal_ts, int8_bal_onnx)):
        quantize_static(
            model_input=str(prep_onnx),
            model_output=str(dst),
            calibration_data_reader=_ArrayCalibReader("images", ts),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            op_types_to_quantize=["Conv"],
        )

    test_rows = load_manifest_split(
        data_dir,
        "test",
        limit=eval_limit if eval_limit > 0 else None,
        include_negatives=True,
    )

    prepared: list[tuple[dict[str, Any], np.ndarray, float, tuple[int, int], tuple[int, int]]] = []
    for r in test_rows:
        img = safe_read_bgr(data_dir / r["image_path"])
        oh, ow = img.shape[:2]
        t, sc, pad = _letterbox_yolo(img, imgsz)
        prepared.append((r, t, sc, pad, (ow, oh)))

    def _run_s1_ort(onnx_p: Path) -> tuple[list[tuple[int | None, list[float] | None, float]], float]:
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(onnx_p), sess_options=so, providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        out_name = sess.get_outputs()[0].name
        for _ in range(5):
            _ = sess.run([out_name], {in_name: prepared[0][1]})
        decoded = []
        t0 = time.perf_counter()
        for _, t, sc, pad, wh in prepared:
            raw = sess.run([out_name], {in_name: t})[0]
            decoded.append(_decode_yolo_top1(raw, sc, pad, wh, conf_th=0.60))
        ms = ((time.perf_counter() - t0) / len(prepared)) * 1000.0
        return decoded, ms

    fp32_dec, fp32_ms = _run_s1_ort(fp32_onnx)
    variants: list[tuple[str, Path, list[tuple[int | None, list[float] | None, float]], float]] = [
        ("FP32_ONNX", fp32_onnx, fp32_dec, fp32_ms)
    ]
    for label, p in (
        (f"INT8_Conv_random({len(rand_ts)})", int8_rand_onnx),
        (f"INT8_Conv_balanced({len(bal_ts)})", int8_bal_onnx),
    ):
        dec, ms = _run_s1_ort(p)
        variants.append((label, p, dec, ms))

    results: list[dict[str, Any]] = []
    for label, path, dec, ms in variants:
        pos_total = 0
        pos_hit = 0
        neg_total = 0
        neg_fp = 0
        cls_agrees = 0
        ious: list[float] = []

        for (r, _, _, _, _), (p_cls, p_box, _), (f_cls, f_box, _) in zip(prepared, dec, fp32_dec):
            is_neg = bool(r.get("is_negative"))
            if is_neg:
                neg_total += 1
                if p_cls is not None:
                    neg_fp += 1
            else:
                pos_total += 1
                if p_cls == int(r["class_id"]):
                    pos_hit += 1
                if f_cls is not None:
                    if p_cls == f_cls:
                        cls_agrees += 1
                    if p_box is not None and f_box is not None:
                        ious.append(_bbox_iou(p_box, f_box))

        fp32_pos_det = sum(1 for (r, *_), (fc, *_) in zip(prepared, fp32_dec) if not r.get("is_negative") and fc is not None)
        results.append(
            {
                "stage": "Stage1_YOLOv8n",
                "variant": label,
                "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
                "cpu_ms": round(ms, 2),
                "pos_top1_acc_at_060": round(pos_hit / max(pos_total, 1), 4),
                "neg_fp_rate_at_060": round(neg_fp / max(neg_total, 1), 4),
                "class_agree_vs_fp32": round(cls_agrees / max(fp32_pos_det, 1), 4),
                "mean_iou_vs_fp32": round(float(np.mean(ious)) if ious else 0.0, 4),
            }
        )
    return results


def _save_reports(s1_rows: list[dict[str, Any]], s2_rows: list[dict[str, Any]], out_dir: Path) -> None:
    payload = {"stage1": s1_rows, "stage2": s2_rows}
    (out_dir / "exp3_results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    all_rows = list(s1_rows) + list(s2_rows)
    with (out_dir / "exp3_results.csv").open("w", newline="", encoding="utf-8") as f:
        keys = sorted({k for r in all_rows for k in r.keys()})
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(all_rows)

    md = [
        "# 실험 3: FP32 vs INT8 정적 양자화(PTQ) 비교 결과",
        "",
        "## 1단계 (YOLOv8n Conv INT8, CPU ONNXRuntime)",
        "| Variant | Size(MB) | CPU(ms) | Pos Top1 Acc | Neg FP Rate | Agree vs FP32 | Mean IoU vs FP32 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in s1_rows:
        md.append(
            f"| `{r['variant']}` | {r['size_mb']:.2f} | {r['cpu_ms']:.2f} | "
            f"**{r['pos_top1_acc_at_060']*100:.1f}%** | {r['neg_fp_rate_at_060']*100:.1f}% | "
            f"{r['class_agree_vs_fp32']*100:.1f}% | {r['mean_iou_vs_fp32']:.4f} |"
        )
    md += [
        "",
        "## 2단계 (ResNet18 QDQ INT8, CPU ONNXRuntime)",
        "| Variant | Size(MB) | CPU(ms) | MAE | RMSE | Within 5% | Grade Acc | MAE vs FP32 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in s2_rows:
        md.append(
            f"| `{r['variant']}` | {r['size_mb']:.2f} | {r['cpu_ms']:.2f} | "
            f"**{r['mae']:.4f}** | {r['rmse']:.4f} | {r['within_5pct']*100:.1f}% | "
            f"**{r['grade_acc']*100:.1f}%** | {r['ratio_mae_vs_fp32']:.5f} |"
        )
    (out_dir / "exp3_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    s1_names = [r["variant"] for r in s1_rows]
    x1 = np.arange(len(s1_names))
    axes[0].bar(x1, [r["pos_top1_acc_at_060"] * 100.0 for r in s1_rows], color="#4c78a8")
    axes[0].set_xticks(x1)
    axes[0].set_xticklabels(s1_names, rotation=18, ha="right", fontsize=8)
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title("Stage 1: FP32 vs INT8 Accuracy")
    axes[0].grid(axis="y", alpha=0.3)

    s2_names = [r["variant"] for r in s2_rows]
    x2 = np.arange(len(s2_names))
    axes[1].bar(x2, [r["grade_acc"] * 100.0 for r in s2_rows], color="#54a24b")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(s2_names, rotation=18, ha="right", fontsize=8)
    axes[1].set_ylim(0, 105)
    axes[1].set_ylabel("Refund Grade Acc (%)")
    axes[1].set_title("Stage 2: FP32 vs INT8 Grade Acc")
    axes[1].grid(axis="y", alpha=0.3)

    axes[2].bar(x2, [r["size_mb"] for r in s2_rows], color="#f58518")
    axes[2].set_xticks(x2)
    axes[2].set_xticklabels(s2_names, rotation=18, ha="right", fontsize=8)
    axes[2].set_ylabel("Model Size (MB)")
    axes[2].set_title("Stage 2: Model Size Reduction")
    axes[2].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "exp3_charts.png", dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="실험 3: FP32 vs INT8 정적 양자화 비교")
    ap.add_argument("--stage1-weights", type=Path, default=Path("runs/stage1_benchmark/yolov8n/weights/best.pt"))
    ap.add_argument("--stage2-weights", type=Path, default=Path("runs/stage2_ratio/resnet18_ratio_v1/weights/best.pt"))
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed/damaged"))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/experiments/exp3_quantization"))
    ap.add_argument("--stage1-imgsz", type=int, default=640)
    ap.add_argument("--calib-random", type=int, default=50)
    ap.add_argument("--calib-balanced", type=int, default=150)
    ap.add_argument("--eval-limit", type=int, default=0)
    args = ap.parse_args(argv)

    w1 = resolve_train_path(args.stage1_weights)
    w2 = resolve_train_path(args.stage2_weights)
    data_dir = resolve_train_path(args.data_dir)
    out_dir = resolve_train_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[Exp3] 2단계 INT8 정적 양자화 평가 시작...")
    s2_rows = _eval_stage2_benchmark(
        w2, data_dir, out_dir, args.calib_random, args.calib_balanced, args.eval_limit
    )
    print("[Exp3] 1단계 INT8 정적 양자화 평가 시작...")
    s1_rows = _eval_stage1_benchmark(
        w1, data_dir, out_dir, args.stage1_imgsz, args.calib_random, args.calib_balanced, args.eval_limit
    )
    _save_reports(s1_rows, s2_rows, out_dir)
    print(f"\n[Exp3 완료] {out_dir / 'exp3_report.md'}")
    print((out_dir / "exp3_report.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
