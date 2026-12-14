"""TOPST AI-G (EnlightSDK) NPU 변환용 정적 ONNX + 보정 이미지 + IF-06 패키지 내보내기."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

TRAIN_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(TRAIN_ROOT / ".ultralytics"))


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


def _sample_calibration_images(data_yaml: Path, out_dir: Path, calib_count: int) -> int:
    if calib_count <= 0 or not data_yaml.exists():
        return 0
    info = _load_yaml(data_yaml)
    root = Path(info["path"]) if info.get("path") else data_yaml.parent
    rel_train = info.get("train", "images/train")
    img_dir = (root / rel_train) if not Path(rel_train).is_absolute() else Path(rel_train)
    lbl_dir = img_dir.parent.parent / "labels" / img_dir.name

    by_cls: dict[str, list[Path]] = defaultdict(list)
    for img_path in sorted(img_dir.glob("*.jpg")):
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        cls_key = "0"
        if lbl_path.exists():
            first_line = lbl_path.read_text(encoding="utf-8").strip().splitlines()
            if first_line:
                cls_key = first_line[0].split()[0]
        by_cls[cls_key].append(img_path)

    if not by_cls:
        return 0

    calib_dir = out_dir / "calib_images"
    if calib_dir.exists():
        shutil.rmtree(calib_dir)
    calib_dir.mkdir(parents=True, exist_ok=True)

    selected: list[Path] = []
    cls_keys = sorted(by_cls.keys(), key=lambda x: int(x) if x.isdigit() else x)
    per_cls = max(1, calib_count // len(cls_keys))
    for ck in cls_keys:
        bucket = by_cls[ck]
        step = max(1, len(bucket) // per_cls)
        selected.extend(bucket[::step][:per_cls])
    selected = selected[:calib_count]

    for p in selected:
        shutil.copy2(p, calib_dir / p.name)
    return len(selected)


def _write_enlight_script(out_dir: Path, onnx_name: str, num_classes: int, model_stem: str) -> Path:
    script = f"""#!/usr/bin/env bash
# TOPST AI-G (EnlightSDK) 변환 참고 스크립트
# 보드/툴킷 환경에 맞게 ENLIGHT_SDK 경로 및 extract 스크립트 경로를 수정하세요.

ENLIGHT_SDK="${{ENLIGHT_SDK:-./EnlightSDK}}"
ONNX_FILE="{onnx_name}"
EXTRACTED_ONNX="{model_stem}_extracted.onnx"
POST_BIN="{model_stem}.bin"
CALIB_DIR="./calib_images"
OUT_ENLIGHT="{model_stem}.enlight"

# 1) 후처리 분리 (EnlightSDK 제공 extract 스크립트 사용)
# bash "$ENLIGHT_SDK/extract_yolo_onnx.sh" "$ONNX_FILE"

# 2) Enlight 포맷 변환 및 INT8 양자화
python "$ENLIGHT_SDK/converter.py" \\
  "$EXTRACTED_ONNX" \\
  --type obj \\
  --add-detection-post-process "$POST_BIN" \\
  --dataset Custom \\
  --dataset-root "$CALIB_DIR" \\
  --output "$OUT_ENLIGHT" \\
  --mean 0 0 0 \\
  --std 1 1 1 \\
  --num-class {num_classes} \\
  --yolo-version v8 \\
  --output-order cl \\
  --dfl-reg-max 16 \\
  --enable-letterbox
"""
    sh_path = out_dir / "enlight_convert_cmd.sh"
    sh_path.write_text(script, encoding="utf-8")
    return sh_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="YOLOv8 -> TOPST AI-G ONNX 패키지 내보내기")
    ap.add_argument("--weights", type=Path, required=True, help="학습된 best.pt 경로")
    ap.add_argument("--data", type=Path, default=Path("data/processed/damaged/dataset.yaml"), help="dataset.yaml 경로")
    ap.add_argument("--out-dir", type=Path, default=Path("exports/aig_v1"), help="내보내기 폴더 (train/ 기준)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--opset", type=int, default=12)
    ap.add_argument("--no-simplify", action="store_true")
    ap.add_argument("--calib-count", type=int, default=150)
    args = ap.parse_args(argv)

    try:
        import onnx  # noqa: F401
    except ImportError:
        print(
            "[오류] 'onnx' 패키지가 설치되어 있지 않습니다.\n"
            "  pip install onnx onnxslim onnxruntime\n"
            "설치 후 다시 실행해 주세요.",
            file=sys.stderr,
        )
        return 1

    from ultralytics import YOLO

    weights = resolve_train_path(args.weights)
    if not weights.exists():
        raise FileNotFoundError(f"가중치 파일이 없습니다: {weights}")
    data_yaml = resolve_train_path(args.data)
    out_dir = resolve_train_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(weights))
    exported = Path(
        model.export(
            format="onnx",
            imgsz=args.imgsz,
            opset=args.opset,
            dynamic=False,
            simplify=not args.no_simplify,
            half=False,
        )
    )

    stem = f"{weights.parent.parent.name}_imgsz{args.imgsz}_opset{args.opset}"
    target_onnx = out_dir / f"{stem}.onnx"
    shutil.copy2(exported, target_onnx)

    names = model.names
    if isinstance(names, dict):
        classes = [names[k] for k in sorted(names.keys(), key=int)]
    else:
        classes = list(names)

    n_calib = _sample_calibration_images(data_yaml, out_dir, args.calib_count)
    sh_path = _write_enlight_script(out_dir, target_onnx.name, len(classes), stem)

    info: dict[str, Any] = {
        "interface": "IF-06",
        "model_version": weights.parent.parent.name,
        "yolo_version": "v8",
        "task": "detect",
        "dfl_reg_max": 16,
        "input_size": [args.imgsz, args.imgsz],
        "input_color": "RGB",
        "normalize": {"mean": [0, 0, 0], "std": [1, 1, 1], "scale": "1/255"},
        "letterbox": True,
        "onnx_opset": args.opset,
        "dynamic": False,
        "fp16": False,
        "num_classes": len(classes),
        "classes": classes,
        "onnx_file": target_onnx.name,
        "calib_images_count": n_calib,
        "enlight_script": sh_path.name,
    }
    info_path = out_dir / "model_info.json"
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[완료] ONNX: {target_onnx}")
    print(f"[완료] 보정 이미지: {n_calib}장 ({out_dir / 'calib_images'})")
    print(f"[완료] IF-06 메타정보: {info_path}")
    print(f"[완료] EnlightSDK 명령 스크립트: {sh_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
