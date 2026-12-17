"""데이터 소스 읽기 + [2][3] EXIF 회전 / sRGB 8비트 디코딩.

YOLO 형식 데이터셋(zip 또는 폴더)의 {split}/images/*.jpg 와 {split}/labels/*.txt 를 읽는다.
"""
from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator, Optional

import numpy as np

from common.image_io import load_srgb8

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")

# 예: 10000_B_DESK_0_101_jpg.rf.<hash>.jpg  → 권종_면_배경_촬영각도_번호
_ROBOFLOW_SUFFIX = re.compile(r"_(jpe?g|png)\.rf\.[0-9a-f]+$", re.IGNORECASE)
_NOTE_NAME = re.compile(r"^(?P<denom>\d+)_(?P<side>[FB])_(?P<bg>[A-Z]+)_(?P<angle>\d+)_(?P<idx>\d+)$")


@dataclass
class Box:
    cls: int
    cx: float
    cy: float
    w: float
    h: float
    polygon: Optional[list[tuple[float, float]]] = None   # 세그멘테이션 라벨이면 정규화 좌표 꼭짓점

    def polygon_pixels(self, img_w: int, img_h: int) -> Optional[np.ndarray]:
        if not self.polygon:
            return None
        return np.round(np.asarray(self.polygon, np.float64) * [img_w, img_h]).astype(np.int32)

    def to_pixels(self, img_w: int, img_h: int) -> tuple[int, int, int, int]:
        """정규화 좌표 → (x0, y0, x1, y1) 픽셀, 이미지 안으로 클리핑."""
        x0 = int(round((self.cx - self.w / 2) * img_w))
        y0 = int(round((self.cy - self.h / 2) * img_h))
        x1 = int(round((self.cx + self.w / 2) * img_w))
        y1 = int(round((self.cy + self.h / 2) * img_h))
        return max(0, x0), max(0, y0), min(img_w, x1), min(img_h, y1)


@dataclass
class FilenameInfo:
    original_file: str
    denomination: Optional[int] = None
    side: Optional[str] = None
    background: Optional[str] = None
    capture_angle: Optional[int] = None
    index: Optional[int] = None

    @property
    def stem(self) -> str:
        return self.original_file.rsplit(".", 1)[0]


@dataclass
class RawItem:
    split: str
    name: str
    data: bytes
    boxes: list[Box] = field(default_factory=list)
    source: str = ""            # SourceSpec.name

    @property
    def filename_info(self) -> FilenameInfo:
        return parse_filename(self.name)


def parse_filename(name: str) -> FilenameInfo:
    stem, ext = name.rsplit(".", 1) if "." in name else (name, "")
    m_suffix = _ROBOFLOW_SUFFIX.search(stem)
    if m_suffix:
        original = stem[: m_suffix.start()] + "." + m_suffix.group(1)
    else:
        original = name
    info = FilenameInfo(original_file=original)
    m = _NOTE_NAME.match(original.rsplit(".", 1)[0])
    if m:
        info.denomination = int(m.group("denom"))
        info.side = m.group("side")
        info.background = m.group("bg")
        info.capture_angle = int(m.group("angle"))
        info.index = int(m.group("idx"))
    return info


def parse_labels(text: str) -> list[Box]:
    boxes = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        # 폴리곤 라벨(세그멘테이션)도 들어올 수 있으니 박스로 환산
        cls = int(float(parts[0]))
        vals = [float(v) for v in parts[1:]]
        if len(vals) == 4:
            boxes.append(Box(cls, *vals))
        elif len(vals) >= 6 and len(vals) % 2 == 0:
            xs, ys = vals[0::2], vals[1::2]
            boxes.append(Box(cls, (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2,
                             max(xs) - min(xs), max(ys) - min(ys), polygon=list(zip(xs, ys))))
    return boxes


NameFilter = Optional[Callable[[str], bool]]


def iter_dataset(path: Path, splits: list[str], select: NameFilter = None, source: str = "") -> Iterator[RawItem]:
    """select: 파일명을 받아 True인 것만 읽는다 (바이트를 읽기 전에 거르므로 빠름)."""
    if path.is_file() and zipfile.is_zipfile(path):
        it = _iter_zip(path, splits, select)
    elif path.is_dir():
        it = _iter_dir(path, splits, select)
    else:
        raise FileNotFoundError(f"데이터 소스를 찾을 수 없음: {path}")
    for item in it:
        item.source = source
        yield item


def _label_path(image_path: str) -> str:
    head, _, tail = image_path.rpartition("/images/")
    return f"{head}/labels/{tail.rsplit('.', 1)[0]}.txt"


def _iter_zip(path: Path, splits: list[str], select: NameFilter) -> Iterator[RawItem]:
    with zipfile.ZipFile(path) as zf:
        names = set(zf.namelist())
        for split in splits:
            prefix = f"{split}/images/"
            for n in sorted(x for x in names if x.startswith(prefix) and x.lower().endswith(IMAGE_EXTS)):
                if select and not select(n.rsplit("/", 1)[-1]):
                    continue
                lp = _label_path(n)
                boxes = parse_labels(zf.read(lp).decode("utf-8")) if lp in names else []
                yield RawItem(split, n.rsplit("/", 1)[-1], zf.read(n), boxes)


def _iter_dir(path: Path, splits: list[str], select: NameFilter) -> Iterator[RawItem]:
    for split in splits:
        img_dir = path / split / "images"
        if not img_dir.is_dir():
            continue
        for p in sorted(img_dir.iterdir()):
            if p.suffix.lower() not in IMAGE_EXTS or (select and not select(p.name)):
                continue
            lp = path / split / "labels" / f"{p.stem}.txt"
            boxes = parse_labels(lp.read_text(encoding="utf-8")) if lp.exists() else []
            yield RawItem(split, p.name, p.read_bytes(), boxes)


def decode(data: bytes) -> np.ndarray:
    """[2] EXIF 회전 적용 + [3] sRGB 8비트 통일."""
    return load_srgb8(data)
