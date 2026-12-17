"""Image preprocessing, un-letterbox coordinate recovery, and dashboard overlay rendering."""
from __future__ import annotations

from typing import Any, Sequence

import cv2
import numpy as np


def letterbox_rgb(
    bgr_img: np.ndarray,
    imgsz: int = 512,
    pad_color: int = 114,
) -> tuple[np.ndarray, float, float, float]:
    """Resize and letterbox a BGR image into NCHW float32 RGB tensor in [0, 1].

    Matches ICD Section 5.2 & 5.3:
      - RGB order
      - pixel / 255.0 (mean=[0,0,0], std=[1,1,1])
      - Gray (114, 114, 114) padding
    Returns:
      (tensor_nchw, r, pad_x, pad_y)
    """
    if bgr_img is None or bgr_img.ndim != 3:
        raise ValueError("Expected HxWxC BGR image")

    orig_h, orig_w = bgr_img.shape[:2]
    r = min(imgsz / float(orig_w), imgsz / float(orig_h))
    new_w = int(round(orig_w * r))
    new_h = int(round(orig_h * r))
    pad_x = (imgsz - new_w) / 2.0
    pad_y = (imgsz - new_h) / 2.0

    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    if (new_w, new_h) != (orig_w, orig_h):
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    canvas = np.full((imgsz, imgsz, 3), pad_color, dtype=np.uint8)
    left = (imgsz - new_w) // 2
    top = (imgsz - new_h) // 2
    canvas[top : top + new_h, left : left + new_w] = rgb

    chw = np.ascontiguousarray(canvas.transpose(2, 0, 1), dtype=np.float32) / 255.0
    nchw = chw[np.newaxis, ...]
    return nchw, r, pad_x, pad_y


def unletterbox_box(
    box_xyxy: Sequence[float],
    orig_w: int,
    orig_h: int,
    imgsz: int = 512,
) -> list[float]:
    """Convert letterboxed [bx1, by1, bx2, by2] in imgsz space to normalized [0, 1] original coords.

    Implements ICD Section 5.3 exact equations:
      r = min(S/W, S/H)
      pad_x = (S - round(W * r)) / 2
      pad_y = (S - round(H * r)) / 2
      x = clip((bx - pad_x) / (r * W), 0, 1)
      y = clip((by - pad_y) / (r * H), 0, 1)
    """
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError(f"Invalid original image dimensions: {orig_w}x{orig_h}")

    r = min(imgsz / float(orig_w), imgsz / float(orig_h))
    pad_x = (imgsz - round(orig_w * r)) / 2.0
    pad_y = (imgsz - round(orig_h * r)) / 2.0

    bx1, by1, bx2, by2 = (float(box_xyxy[0]), float(box_xyxy[1]), float(box_xyxy[2]), float(box_xyxy[3]))
    denom_x = r * float(orig_w)
    denom_y = r * float(orig_h)

    x1 = float(np.clip((bx1 - pad_x) / denom_x, 0.0, 1.0))
    y1 = float(np.clip((by1 - pad_y) / denom_y, 0.0, 1.0))
    x2 = float(np.clip((bx2 - pad_x) / denom_x, 0.0, 1.0))
    y2 = float(np.clip((by2 - pad_y) / denom_y, 0.0, 1.0))

    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1

    return [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]


def _extract_det_fields(det: Any) -> tuple[str, float, Sequence[float]]:
    if isinstance(det, dict):
        return str(det["label"]), float(det["conf"]), det["box"]
    return str(det.label), float(det.conf), det.box


def render_overlay_jpeg(
    bgr_img: np.ndarray,
    detections: Sequence[Any],
    zone: Sequence[float],
    infer_ms: float,
    out_size: tuple[int, int] = (480, 360),
    quality: int = 60,
) -> bytes:
    """Render monitoring zone, detections, and latency onto a resized copy for `{team}/{cam}/frame`.

    Never mutates the caller's image or clean JPEG buffer.
    """
    out_w, out_h = out_size
    canvas = cv2.resize(bgr_img, (out_w, out_h), interpolation=cv2.INTER_LINEAR)

    # Yellow monitoring zone box (BGR: 0, 255, 255)
    if len(zone) == 4:
        zx1 = int(round(float(np.clip(zone[0], 0.0, 1.0)) * (out_w - 1)))
        zy1 = int(round(float(np.clip(zone[1], 0.0, 1.0)) * (out_h - 1)))
        zx2 = int(round(float(np.clip(zone[2], 0.0, 1.0)) * (out_w - 1)))
        zy2 = int(round(float(np.clip(zone[3], 0.0, 1.0)) * (out_h - 1)))
        cv2.rectangle(canvas, (zx1, zy1), (zx2, zy2), (0, 220, 255), 1)

    for det in detections:
        label, conf, box = _extract_det_fields(det)
        x1 = int(round(float(np.clip(box[0], 0.0, 1.0)) * out_w))
        y1 = int(round(float(np.clip(box[1], 0.0, 1.0)) * out_h))
        x2 = int(round(float(np.clip(box[2], 0.0, 1.0)) * out_w))
        y2 = int(round(float(np.clip(box[3], 0.0, 1.0)) * out_h))

        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 220, 0), 2)
        text = f"{label} {int(round(conf * 100))}%"
        ty = max(16, y1 - 6)
        cv2.putText(canvas, text, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, text, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)

    badge = f"AI-G {infer_ms:.1f}ms"
    cv2.putText(canvas, badge, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(canvas, badge, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    ok, encoded = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("Failed to encode overlay JPEG")
    return encoded.tobytes()
