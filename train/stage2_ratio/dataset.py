"""2단계 잔존 비율 학습·추론용 ROI 크롭, 레터박스 및 PyTorch Dataset."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

GRADE_NAMES: list[str] = ["void", "half", "full"]
GRADE_TO_ID: dict[str, int] = {"void": 0, "invalid": 0, "half": 1, "full": 2}
CLASS_NAMES_8: list[str] = [
    "1000_F",
    "1000_B",
    "5000_F",
    "5000_B",
    "10000_F",
    "10000_B",
    "50000_F",
    "50000_B",
]
_CLASS_INDEX_8: dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES_8)}
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def normalize_grade(name: str) -> str:
    """레거시 체크포인트/매니페스트의 'invalid' 를 팀 표준 'void' 로 정규화한다."""
    g = str(name).strip().lower()
    return "void" if g == "invalid" else g


def extract_ratio_01(row: dict[str, Any]) -> float:
    """remaining_ratio(0~1) 또는 area_ratio(0~100 %) 를 0~1 범위 실수로 정규화한다."""
    if row.get("remaining_ratio") is not None:
        val = float(row["remaining_ratio"])
        return val / 100.0 if val > 1.01 else val
    if row.get("area_ratio") is not None:
        return float(row["area_ratio"]) / 100.0
    raise KeyError("샘플 메타데이터에 remaining_ratio 또는 area_ratio 가 없습니다.")


def extract_bbox_xyxy(row: dict[str, Any], data_dir: Path | None = None) -> list[float]:
    """bbox_xyxy 를 우선 사용하고, 없으면 mask_path 또는 note_quad 에서 BBox 를 유도한다."""
    bbox = row.get("bbox_xyxy")
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        return [float(v) for v in bbox]

    if data_dir is not None and row.get("mask_path"):
        mask_p = data_dir / str(row["mask_path"])
        if mask_p.exists():
            data = np.fromfile(str(mask_p), dtype=np.uint8)
            if data.size > 0:
                msk = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
                if msk is not None:
                    ys, xs = np.where(msk > 127)
                    if ys.size > 0:
                        return [
                            float(xs.min()),
                            float(ys.min()),
                            float(xs.max() + 1),
                            float(ys.max() + 1),
                        ]

    quad = row.get("note_quad")
    if isinstance(quad, (list, tuple)) and len(quad) >= 3:
        pts = np.asarray(quad, dtype=np.float32)
        return [
            float(pts[:, 0].min()),
            float(pts[:, 1].min()),
            float(pts[:, 0].max()),
            float(pts[:, 1].max()),
        ]

    raise KeyError("샘플 메타데이터에 bbox_xyxy, mask_path, note_quad 중 유효한 BBox 정보가 없습니다.")


def safe_read_bgr(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        raise IOError(f"빈 이미지 파일: {path}")
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        raise IOError(f"이미지 디코딩 실패: {path}")
    return img


def crop_and_letterbox(
    img_bgr: np.ndarray,
    bbox_xyxy: Sequence[float],
    img_size: int = 256,
    pad_ratio: float = 0.08,
    jitter_ratio: float = 0.0,
    loose_box_prob: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """BBox 영역을 여백 포함해 자르고, 종횡비를 유지한 채 회색(114) 패딩 레터박스로 변환한다 (RGB uint8)."""
    h_img, w_img = img_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    bw = max(x2 - x1, 2.0)
    bh = max(y2 - y1, 2.0)

    eff_pad = pad_ratio
    if rng is not None and loose_box_prob > 0.0 and rng.random() < loose_box_prob:
        eff_pad = float(rng.uniform(pad_ratio, 0.25))

    pad_x = bw * eff_pad
    pad_y = bh * eff_pad

    if rng is not None and jitter_ratio > 0.0:
        jx1 = float(rng.uniform(-jitter_ratio, jitter_ratio)) * bw
        jy1 = float(rng.uniform(-jitter_ratio, jitter_ratio)) * bh
        jx2 = float(rng.uniform(-jitter_ratio, jitter_ratio)) * bw
        jy2 = float(rng.uniform(-jitter_ratio, jitter_ratio)) * bh
    else:
        jx1 = jy1 = jx2 = jy2 = 0.0

    cx1 = max(0, min(w_img - 2, int(round(x1 - pad_x + jx1))))
    cy1 = max(0, min(h_img - 2, int(round(y1 - pad_y + jy1))))
    cx2 = max(cx1 + 2, min(w_img, int(round(x2 + pad_x + jx2))))
    cy2 = max(cy1 + 2, min(h_img, int(round(y2 + pad_y + jy2))))

    crop_bgr = img_bgr[cy1:cy2, cx1:cx2]
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    ch, cw = crop_rgb.shape[:2]

    scale = min(img_size / max(cw, 1), img_size / max(ch, 1))
    nw = max(1, min(img_size, round(cw * scale)))
    nh = max(1, min(img_size, round(ch * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(crop_rgb, (nw, nh), interpolation=interp)

    canvas = np.full((img_size, img_size, 3), 114, dtype=np.uint8)
    top = (img_size - nh) // 2
    left = (img_size - nw) // 2
    canvas[top : top + nh, left : left + nw] = resized
    return canvas


def _augment_roi_rgb(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """면적·종횡비를 보존하는 90도 회전 및 약한 조명/노이즈 증강 (좌우/상하 반전 금지)."""
    k = int(rng.integers(0, 4))
    if k:
        rgb = np.ascontiguousarray(np.rot90(rgb, k))

    out = rgb.astype(np.float32)
    if rng.random() < 0.7:
        alpha = float(rng.uniform(0.85, 1.15))
        beta = float(rng.uniform(-16.0, 16.0))
        out = out * alpha + beta
    if rng.random() < 0.5:
        dt = float(rng.uniform(-10.0, 10.0))
        out[:, :, 0] += dt * 0.6
        out[:, :, 2] -= dt * 0.6
    out = np.clip(out, 0, 255).astype(np.uint8)

    if rng.random() < 0.2:
        out = cv2.GaussianBlur(out, (3, 3), float(rng.uniform(0.4, 0.9)))
    if rng.random() < 0.25:
        noise = rng.normal(0.0, float(rng.uniform(1.5, 5.0)), size=out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return out


def preprocess_rgb_to_tensor(rgb: np.ndarray) -> torch.Tensor:
    """RGB uint8 (H, W, 3) -> ImageNet 정규화된 float32 텐서 (3, H, W)."""
    arr = rgb.astype(np.float32) / 255.0
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
    std = np.asarray(IMAGENET_STD, dtype=np.float32)
    arr = (arr - mean) / std
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


def _resolve_label_sources(source: Path, split: str) -> list[Path]:
    if source.is_dir():
        for cand in (
            source / "labels" / f"{split}.jsonl",
            source / f"{split}.jsonl",
            source / "manifest.jsonl",
        ):
            if cand.exists():
                return [cand]
        return []
    if source.exists():
        return [source]
    if source.name == "manifest.jsonl":
        alt = source.parent / "labels" / f"{split}.jsonl"
        if alt.exists():
            return [alt]
    return []


def load_manifest_split(
    manifest_path: Path,
    split: str,
    limit: int | None = None,
    seed: int = 42,
    include_negatives: bool = False,
) -> list[dict[str, Any]]:
    """labels/{split}.jsonl 또는 레거시 manifest.jsonl 에서 split 별 샘플을 로드한다."""
    files = _resolve_label_sources(manifest_path, split)
    if not files:
        raise FileNotFoundError(f"라벨 jsonl 또는 manifest.jsonl 이 없습니다: {manifest_path}")

    rows: list[dict[str, Any]] = []
    for fpath in files:
        with fpath.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if r.get("split") is not None and r.get("split") != split:
                    continue

                raw_grade = str(r.get("refund_grade") or r.get("verdict") or "").strip().lower()
                is_neg = bool(r.get("is_negative")) or int(r.get("denomination", 0)) <= 0 or raw_grade == "none"
                if is_neg and not include_negatives:
                    continue

                row = dict(r)
                row["is_negative"] = is_neg
                if is_neg:
                    row.setdefault("class_id", -1)
                    row.setdefault("class_name", "background")
                    row.setdefault("remaining_ratio", 0.0)
                    row.setdefault("refund_grade", "none")
                else:
                    row["remaining_ratio"] = extract_ratio_01(row)
                    row["refund_grade"] = normalize_grade(raw_grade)
                    if not row.get("class_name") and row.get("side") in ("F", "B"):
                        row["class_name"] = f"{int(row['denomination'])}_{row['side']}"
                    if row.get("class_id") is None or int(row["class_id"]) < 0:
                        row["class_id"] = _CLASS_INDEX_8.get(str(row.get("class_name", "")), -1)
                rows.append(row)

    if limit is not None and limit > 0 and len(rows) > limit:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(rows), size=limit, replace=False)
        rows = [rows[int(i)] for i in sorted(idx)]
    return rows


class BanknoteRatioDataset(Dataset):
    def __init__(
        self,
        data_dir: Path,
        rows: list[dict[str, Any]],
        *,
        img_size: int = 256,
        crop_pad_ratio: float = 0.08,
        bbox_jitter_ratio: float = 0.06,
        loose_box_prob: float = 0.20,
        is_train: bool = True,
        seed: int = 42,
    ) -> None:
        self.data_dir = data_dir
        self.rows = rows
        self.img_size = img_size
        self.crop_pad_ratio = crop_pad_ratio
        self.bbox_jitter_ratio = bbox_jitter_ratio if is_train else 0.0
        self.loose_box_prob = loose_box_prob if is_train else 0.0
        self.is_train = is_train
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
        row = self.rows[index]
        img_bgr = safe_read_bgr(self.data_dir / row["image_path"])
        bbox = extract_bbox_xyxy(row, self.data_dir)
        rgb = crop_and_letterbox(
            img_bgr,
            bbox,
            img_size=self.img_size,
            pad_ratio=self.crop_pad_ratio,
            jitter_ratio=self.bbox_jitter_ratio,
            loose_box_prob=self.loose_box_prob,
            rng=self.rng if self.is_train else None,
        )
        if self.is_train:
            rgb = _augment_roi_rgb(rgb, self.rng)

        tensor = preprocess_rgb_to_tensor(rgb)
        ratio = torch.tensor(extract_ratio_01(row), dtype=torch.float32)
        grade_str = normalize_grade(str(row.get("refund_grade") or row.get("verdict")))
        grade_id = torch.tensor(GRADE_TO_ID[grade_str], dtype=torch.long)
        return tensor, ratio, grade_id, str(row["sample_id"])
