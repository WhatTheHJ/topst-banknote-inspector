"""2단계 잔존 비율 모델 -> TOPST AI-G (EnlightSDK) 정적 FP32 ONNX + 보정 이미지 내보내기."""
from __future__ import annotations

import argparse
import inspect
import json
import os
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

TRAIN_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(TRAIN_ROOT / ".ultralytics"))

if str(TRAIN_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAIN_ROOT))

from stage2_ratio.dataset import (
    GRADE_NAMES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    crop_and_letterbox,
    extract_bbox_xyxy,
    load_manifest_split,
    safe_read_bgr,
)
from stage2_ratio.model import BanknoteRatioNet


def resolve_train_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (TRAIN_ROOT / p).resolve()


def _save_jpg(path: Path, img_bgr: np.ndarray, quality: int = 92) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise IOError(f"JPG 인코딩 실패: {path}")
    path.write_bytes(buf.tobytes())


def _export_calibration_rois(
    manifest_source: Path,
    data_dir: Path,
    out_dir: Path,
    img_size: int,
    crop_pad_ratio: float,
    calib_count: int,
) -> int:
    if calib_count <= 0:
        return 0
    try:
        rows = load_manifest_split(manifest_source, "train")
    except FileNotFoundError:
        return 0
    if not rows:
        return 0

    by_grade: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_grade[str(r["refund_grade"])].append(r)

    calib_dir = out_dir / "calib_images"
    if calib_dir.exists():
        shutil.rmtree(calib_dir)
    calib_dir.mkdir(parents=True, exist_ok=True)

    selected: list[dict[str, Any]] = []
    keys = sorted(by_grade.keys())
    per_grade = max(1, calib_count // len(keys))
    for k in keys:
        bucket = by_grade[k]
        step = max(1, len(bucket) // per_grade)
        selected.extend(bucket[::step][:per_grade])
    selected = selected[:calib_count]

    saved = 0
    for r in selected:
        img_bgr = safe_read_bgr(data_dir / r["image_path"])
        bbox = extract_bbox_xyxy(r, data_dir)
        roi_rgb = crop_and_letterbox(
            img_bgr,
            bbox,
            img_size=img_size,
            pad_ratio=crop_pad_ratio,
        )
        roi_bgr = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2BGR)
        _save_jpg(calib_dir / f"{r['sample_id']}.jpg", roi_bgr, quality=95)
        saved += 1
    return saved


def _write_enlight_script(out_dir: Path, onnx_name: str, model_stem: str, img_size: int) -> Path:
    mean_255 = [round(m * 255.0, 4) for m in IMAGENET_MEAN]
    std_255 = [round(s * 255.0, 4) for s in IMAGENET_STD]
    script = f"""#!/usr/bin/env bash
# TOPST AI-G (EnlightSDK) 2단계 잔존 비율 회귀 모델 변환 참고 스크립트
# 입력 크기: {img_size}x{img_size} RGB ROI (회색 114 패딩 레터박스)
# 출력 텐서: (1, 4) -> [remaining_ratio, logit_void, logit_half, logit_full]

ENLIGHT_SDK="${{ENLIGHT_SDK:-./EnlightSDK}}"
ONNX_FILE="{onnx_name}"
CALIB_DIR="./calib_images"
OUT_ENLIGHT="{model_stem}.enlight"

python "$ENLIGHT_SDK/converter.py" \\
  "$ONNX_FILE" \\
  --type custom \\
  --dataset Custom \\
  --dataset-root "$CALIB_DIR" \\
  --output "$OUT_ENLIGHT" \\
  --mean {mean_255[0]} {mean_255[1]} {mean_255[2]} \\
  --std {std_255[0]} {std_255[1]} {std_255[2]}
"""
    sh_path = out_dir / "enlight_convert_cmd.sh"
    sh_path.write_text(script, encoding="utf-8")
    return sh_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="2단계 잔존 비율 모델 -> TOPST AI-G ONNX 내보내기")
    ap.add_argument("--weights", type=Path, required=True, help="학습된 2단계 best.pt 경로")
    ap.add_argument("--manifest", type=Path, default=None, help="labels jsonl 또는 manifest.jsonl 경로 (미지정 시 data-dir 기준)")
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed/damaged"))
    ap.add_argument("--out-dir", type=Path, default=Path("exports/aig_stage2_v1"))
    ap.add_argument("--opset", type=int, default=12)
    ap.add_argument("--no-simplify", action="store_true")
    ap.add_argument("--calib-count", type=int, default=150)
    args = ap.parse_args(argv)

    try:
        import onnx
        import onnxruntime as ort
    except ImportError:
        print("[오류] 'onnx' 또는 'onnxruntime' 이 설치되어 있지 않습니다.", file=sys.stderr)
        return 1

    weights = resolve_train_path(args.weights)
    if not weights.exists():
        raise FileNotFoundError(f"가중치 파일이 없습니다: {weights}")

    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    backbone = str(ckpt.get("backbone", "resnet18"))
    img_size = int(ckpt.get("img_size", 256))
    crop_pad_ratio = float(ckpt.get("crop_pad_ratio", 0.08))
    thresholds = ckpt.get("refund_thresholds", {"full_min": 0.75, "half_min": 0.40})

    model = BanknoteRatioNet(backbone=backbone, pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    out_dir = resolve_train_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_name = weights.parent.parent.name
    stem = f"{run_name}_{backbone}_imgsz{img_size}_opset{args.opset}"
    onnx_path = out_dir / f"{stem}.onnx"

    dummy = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)
    export_kwargs: dict[str, Any] = {
        "opset_version": args.opset,
        "input_names": ["images"],
        "output_names": ["output"],
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(model, dummy, str(onnx_path), **export_kwargs)
        pt_out = model(dummy).numpy()

    if not args.no_simplify:
        try:
            import onnxslim
            slim_model = onnxslim.slim(str(onnx_path))
            onnx.save(slim_model, str(onnx_path))
        except Exception as exc:
            print(f"[경고] onnxslim 생략: {exc}", file=sys.stderr)

    onnx.checker.check_model(str(onnx_path))
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(["output"], {"images": dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    if max_diff >= 1e-4:
        raise RuntimeError(f"ONNX 수치 불일치 (max_abs_diff={max_diff:.6f})")

    data_dir = resolve_train_path(args.data_dir)
    manifest_src = resolve_train_path(args.manifest) if args.manifest else data_dir
    n_calib = _export_calibration_rois(
        manifest_src,
        data_dir,
        out_dir,
        img_size=img_size,
        crop_pad_ratio=crop_pad_ratio,
        calib_count=args.calib_count,
    )
    sh_path = _write_enlight_script(out_dir, onnx_path.name, stem, img_size)

    info = {
        "interface": "IF-06",
        "stage": 2,
        "model_version": run_name,
        "task": "ratio_regression_and_refund_grade",
        "backbone": backbone,
        "input_size": [img_size, img_size],
        "input_color": "RGB",
        "letterbox": True,
        "letterbox_pad_rgb": [114, 114, 114],
        "crop_pad_ratio": crop_pad_ratio,
        "normalize": {"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD), "scale": "1/255"},
        "onnx_opset": args.opset,
        "dynamic": False,
        "fp16": False,
        "onnx_file": onnx_path.name,
        "ort_max_abs_diff": round(max_diff, 8),
        "output_schema": ["remaining_ratio", "logit_void", "logit_half", "logit_full"],
        "grade_names": list(GRADE_NAMES),
        "refund_thresholds": thresholds,
        "calib_images_count": n_calib,
        "enlight_script": sh_path.name,
    }
    info_path = out_dir / "model_info.json"
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[완료] ONNX: {onnx_path} (ort max_abs_diff={max_diff:.2e})")
    print(f"[완료] 보정 ROI 이미지: {n_calib}장 ({out_dir / 'calib_images'})")
    print(f"[완료] IF-06 메타정보: {info_path}")
    print(f"[완료] EnlightSDK 명령 스크립트: {sh_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
