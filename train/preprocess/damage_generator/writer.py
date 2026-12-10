"""손상 이미지, 손상 마스크, 라벨 저장."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from common.image_io import save_png

from .schema import Label

SUBDIRS = ("images", "masks", "labels")


def prepare_output(out_dir: Path, overwrite: bool) -> None:
    """기존 결과가 있으면 overwrite 일 때만 지운다 (.gitkeep 은 남김)."""
    existing = [p for d in SUBDIRS for p in (out_dir / d).glob("*") if p.name != ".gitkeep"]
    if existing and not overwrite:
        raise FileExistsError(f"{out_dir} 에 기존 결과가 있음. --overwrite 로 다시 생성")
    for p in existing:
        shutil.rmtree(p) if p.is_dir() else p.unlink()
    for d in SUBDIRS:
        (out_dir / d).mkdir(parents=True, exist_ok=True)


def save_jpeg(path: Path, img: np.ndarray, quality: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise IOError(f"JPEG 인코딩 실패: {path}")
    path.write_bytes(buf.tobytes())


def save_sample(out_dir: Path, label: Label, image: np.ndarray, mask: np.ndarray, jpeg_quality: int) -> None:
    save_jpeg(out_dir / label.image_path, image, jpeg_quality)
    save_png(out_dir / label.mask_path, mask)


def write_labels(out_dir: Path, split: str, labels: Iterable[dict]) -> Path:
    path = out_dir / "labels" / f"{split}.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for lab in sorted(labels, key=lambda d: d["sample_id"]):
            f.write(json.dumps(lab, ensure_ascii=False) + "\n")
    return path


def write_summary(out_dir: Path, summary: dict) -> None:
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
