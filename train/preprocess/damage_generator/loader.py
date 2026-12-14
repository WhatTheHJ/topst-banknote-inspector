"""banknote_normalizer 출력(템플릿, 마스크, 메타데이터) 로드 + 원본 사진 단위 split 배정."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from common.image_io import read_image

from .config import SPLITS


@dataclass(frozen=True)
class BaseNote:
    sample_id: str
    dataset: str
    original_file: str
    denomination: int
    side: str
    template_path: Path
    mask_path: Path
    source_file: str = ""                          # 원본 zip 안 파일명 (실사 손상 없음 샘플용)
    raw_split: str = ""                            # 원본 zip 안 split 폴더
    corners_xy: tuple = ()                         # 원본 사진 좌표의 지폐 네 모서리
    n_boxes: int = 0                               # 원본 사진 속 지폐 수

    @property
    def group(self) -> tuple[int, str]:
        return self.denomination, self.side

    @property
    def photo_key(self) -> str:
        """같은 원본 사진에서 나온 지폐(박스)는 같은 split 으로 간다."""
        return f"{self.dataset}/{self.original_file}"


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_bases(input_dir: Path, include_quarantine: bool = False) -> list[BaseNote]:
    rows = _read_jsonl(input_dir / "manifest.jsonl")
    if include_quarantine:
        rows += _read_jsonl(input_dir / "quarantine.jsonl")
    if not rows:
        raise FileNotFoundError(f"정규화 결과가 없음: {input_dir / 'manifest.jsonl'}")
    out = []
    for r in rows:
        if r.get("review") == "rejected" or r.get("side") not in ("F", "B"):
            continue
        out.append(BaseNote(r["sample_id"], r["dataset"], r["original_file"], int(r["denomination"]),
                            r["side"], input_dir / r["template_path"], input_dir / r["mask_path"],
                            r.get("source_file", ""), r.get("split", ""),
                            tuple(tuple(map(float, c)) for c in r.get("corners_xy") or ()),
                            int((r.get("extra") or {}).get("n_boxes_in_image") or 0)))
    return sorted(out, key=lambda b: b.sample_id)


def assign_split(key: str, ratios: dict[str, float], seed: int) -> str:
    """키 해시 기반 → 데이터가 늘어도 기존 샘플의 split 이 바뀌지 않는다."""
    h = int(hashlib.md5(f"{seed}:{key}".encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    acc = 0.0
    for s in SPLITS:
        acc += ratios[s]
        if h < acc:
            return s
    return SPLITS[-1]


def load_note(base: BaseNote) -> tuple[np.ndarray, np.ndarray]:
    tpl = read_image(base.template_path, cv2.IMREAD_COLOR)
    mask = read_image(base.mask_path, cv2.IMREAD_GRAYSCALE)
    if tpl is None or mask is None:
        raise IOError(f"템플릿/마스크 읽기 실패: {base.sample_id}")
    if tpl.shape[:2] != mask.shape:
        raise ValueError(f"템플릿과 마스크 크기 다름: {base.sample_id}")
    return tpl, mask


class RawPhotoReader:
    """정규화 전 원본 사진 읽기 (실사 손상 없음 샘플). 작업자 프로세스마다 zip 을 한 번만 연다."""

    def __init__(self, normalize_config: str | Path | None = None):
        from banknote_normalizer.config import load_config as load_norm_config
        self._specs = {s.name: s for s in load_norm_config(normalize_config).sources}
        self._zips: dict[str, object] = {}

    def is_stretched(self, dataset: str) -> bool:
        return self._specs[dataset].stretched

    def read(self, base: BaseNote) -> np.ndarray:
        import zipfile

        from common.image_io import load_srgb8
        spec = self._specs[base.dataset]
        member = f"{base.raw_split}/images/{base.source_file}"
        if spec.path.is_dir():
            data = (spec.path / member).read_bytes()
        else:
            zf = self._zips.get(base.dataset)
            if zf is None:
                zf = self._zips[base.dataset] = zipfile.ZipFile(spec.path)
            data = zf.read(member)
        return load_srgb8(data)
