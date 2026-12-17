"""이미지 읽기/쓰기 공통 함수.

load_srgb8: 디코딩 시점에 EXIF 회전을 적용하고, ICC 프로파일이 있으면 sRGB로 변환한 뒤
8비트 3채널(BGR, OpenCV 순서)로 통일해서 돌려준다.
"""
from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageOps

_SRGB = ImageCms.createProfile("sRGB")
_16BIT_MODES = {"I;16", "I;16B", "I;16L", "I;16N"}


def _to_8bit(im: Image.Image) -> Image.Image:
    if im.mode in _16BIT_MODES:
        arr = np.asarray(im, dtype=np.uint16)
        return Image.fromarray((arr // 257).astype(np.uint8), "L")
    if im.mode in ("I", "F"):
        arr = np.asarray(im, dtype=np.float64)
        hi = 65535.0 if arr.max() > 255 else 255.0
        return Image.fromarray(np.clip(arr / hi * 255.0, 0, 255).astype(np.uint8), "L")
    return im


def load_srgb8(data: bytes) -> np.ndarray:
    """바이트 → EXIF 회전 적용 → sRGB → uint8 BGR (H, W, 3)."""
    with Image.open(io.BytesIO(data)) as src:
        im = ImageOps.exif_transpose(src)
    im = _to_8bit(im)

    icc = im.info.get("icc_profile")
    if icc:
        try:
            if im.mode not in ("RGB", "CMYK"):
                im = im.convert("RGB")
            src_profile = ImageCms.ImageCmsProfile(io.BytesIO(icc))
            im = ImageCms.profileToProfile(im, src_profile, _SRGB, outputMode="RGB")
        except (ImageCms.PyCMSError, OSError, ValueError):
            pass  # 깨진 프로파일은 무시하고 sRGB로 간주

    if im.mode == "RGBA" or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[-1])
        im = bg
    im = im.convert("RGB")
    return cv2.cvtColor(np.asarray(im, dtype=np.uint8), cv2.COLOR_RGB2BGR)


def save_png(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise IOError(f"PNG 인코딩 실패: {path}")
    path.write_bytes(buf.tobytes())  # 한글/공백 경로에서도 안전


def read_image(path: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), flags)
