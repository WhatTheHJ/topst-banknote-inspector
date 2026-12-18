"""1단계 YOLOv8 Detect 학습 스크립트 (train/ 에서 실행: python stage1_yolo/train.py)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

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


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path else Path(__file__).resolve().parent / "config.yaml"
    return _load_yaml(cfg_path)


def _validate_dataset(data_yaml: Path) -> dict[str, Any]:
    if not data_yaml.exists():
        raise FileNotFoundError(f"dataset.yaml 이 없습니다: {data_yaml}")
    info = _load_yaml(data_yaml)
    root = Path(info["path"]) if info.get("path") else data_yaml.parent
    for split_key in ("train", "val"):
        rel = info.get(split_key)
        if not rel:
            raise ValueError(f"dataset.yaml 에 '{split_key}' 경로가 없습니다.")
        img_dir = (root / rel) if not Path(rel).is_absolute() else Path(rel)
        if not img_dir.exists() or not any(img_dir.iterdir()):
            raise FileNotFoundError(f"{split_key} 이미지 폴더가 비어 있거나 없습니다: {img_dir}")
    return info


def _clean_metrics(results_obj: Any) -> dict[str, float]:
    raw = getattr(results_obj, "results_dict", {}) or {}
    out: dict[str, float] = {}
    for k, v in raw.items():
        try:
            out[str(k)] = round(float(v), 6)
        except (TypeError, ValueError):
            pass
    return out


def build_model_info(
    *,
    model_version: str,
    base_model: str,
    imgsz: int,
    dataset_info: dict[str, Any],
    best_weights: Path,
    metrics: dict[str, dict[str, float]],
) -> dict[str, Any]:
    names_raw = dataset_info.get("names", {})
    if isinstance(names_raw, list):
        classes = list(names_raw)
    else:
        classes = [names_raw[k] for k in sorted(names_raw.keys(), key=int)]
    return {
        "interface": "IF-06",
        "model_version": model_version,
        "yolo_version": "v8",
        "task": "detect",
        "dfl_reg_max": 16,
        "base_model": base_model,
        "input_size": [imgsz, imgsz],
        "input_color": "RGB",
        "letterbox": True,
        "num_classes": len(classes),
        "classes": classes,
        "best_weights": best_weights.resolve().as_posix(),
        "metrics": metrics,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="1단계 YOLOv8 Detect 지폐 검출 학습")
    ap.add_argument("--config", type=Path, help="설정 파일 (기본 stage1_yolo/config.yaml)")
    ap.add_argument("--model", help="초기 가중치 또는 모델 YAML (예: yolov8n.pt, yolov8s.pt)")
    ap.add_argument("--data", type=Path, help="dataset.yaml 경로")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--imgsz", type=int)
    ap.add_argument("--device")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--name")
    ap.add_argument("--fraction", type=float)
    ap.add_argument("--patience", type=int)
    ap.add_argument("--skip-test", action="store_true", help="학습 후 test split 평가 생략")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    data_yaml = resolve_train_path(args.data or cfg["data"])
    dataset_info = _validate_dataset(data_yaml)

    model_spec = str(args.model or cfg["model"])
    epochs = int(args.epochs if args.epochs is not None else cfg["epochs"])
    batch = int(args.batch if args.batch is not None else cfg["batch"])
    imgsz = int(args.imgsz if args.imgsz is not None else cfg["imgsz"])
    workers = int(args.workers if args.workers is not None else cfg["workers"])
    patience = int(args.patience if args.patience is not None else cfg.get("patience", 15))
    fraction = float(args.fraction if args.fraction is not None else cfg.get("fraction", 1.0))
    name = str(args.name or cfg["name"])
    project_dir = resolve_train_path(cfg["project"])

    device = str(args.device if args.device is not None else cfg.get("device", "0"))
    if device != "cpu" and not torch.cuda.is_available():
        print("[경고] CUDA 장치를 찾을 수 없어 CPU 모드로 전환합니다.", file=sys.stderr)
        device = "cpu"

    aug = cfg.get("augmentation", {})
    model = YOLO(model_spec)

    train_res = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=workers,
        patience=patience,
        optimizer=str(cfg.get("optimizer", "auto")),
        lr0=float(cfg.get("lr0", 0.01)),
        seed=int(cfg.get("seed", 42)),
        fraction=fraction,
        project=str(project_dir),
        name=name,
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

    save_dir = Path(getattr(train_res, "save_dir", project_dir / name))
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = save_dir / "weights" / "last.pt"

    eval_model = YOLO(str(best_pt))
    val_res = eval_model.val(data=str(data_yaml), split="val", imgsz=imgsz, device=device, workers=workers)
    metrics: dict[str, dict[str, float]] = {"val": _clean_metrics(val_res)}

    if not args.skip_test and dataset_info.get("test"):
        test_res = eval_model.val(data=str(data_yaml), split="test", imgsz=imgsz, device=device, workers=workers)
        metrics["test"] = _clean_metrics(test_res)

    model_info = build_model_info(
        model_version=name,
        base_model=model_spec,
        imgsz=imgsz,
        dataset_info=dataset_info,
        best_weights=best_pt,
        metrics=metrics,
    )
    info_path = save_dir / "model_info.json"
    info_path.write_text(json.dumps(model_info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[완료] 학습 가중치: {best_pt}")
    print(f"[완료] IF-06 메타정보: {info_path}")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
