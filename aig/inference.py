"""Stage 1 YOLOv8 banknote detection engines (NPU, ONNXRuntime, Mock)."""
from __future__ import annotations

import ctypes
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .config import CLASSES
from .preprocess import letterbox_rgb, unletterbox_box


@dataclass
class Detection:
    """Single Stage 1 detection in original-frame normalized [0, 1] coordinates."""

    cls_id: int
    label: str
    conf: float
    box: list[float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "cls_id": int(self.cls_id),
            "label": str(self.label),
            "conf": round(float(self.conf), 3),
            "box": [float(v) for v in self.box],
        }


def _nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> list[int]:
    """Pure-NumPy greedy NMS on (N, 4) xyxy boxes."""
    if len(boxes) == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]

    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[order[1:]] - inter
        iou = np.where(union > 0.0, inter / union, 0.0)
        inds = np.where(iou <= iou_thresh)[0]
        order = order[inds + 1]
    return keep


def decode_yolov8_output(
    raw_output: np.ndarray,
    orig_w: int,
    orig_h: int,
    imgsz: int,
    conf_thresh: float,
    iou_thresh: float,
) -> list[Detection]:
    """Decode raw YOLOv8 Detect tensor (1, 4+C, N) or (1, N, 4+C) into un-letterboxed Detections."""
    preds = np.squeeze(raw_output, axis=0)
    if preds.ndim != 2:
        raise ValueError(f"Unexpected YOLOv8 output shape: {raw_output.shape}")

    num_classes = len(CLASSES)
    expected_cols = 4 + num_classes
    if preds.shape[0] == expected_cols and preds.shape[1] != expected_cols:
        preds = preds.T
    elif preds.shape[1] != expected_cols:
        raise ValueError(f"Unexpected YOLOv8 channel count in shape {raw_output.shape}, expected {expected_cols}")

    cls_scores = preds[:, 4:]
    cls_ids = np.argmax(cls_scores, axis=1)
    confs = cls_scores[np.arange(preds.shape[0]), cls_ids]

    mask = confs >= float(conf_thresh)
    if not np.any(mask):
        return []

    filtered_boxes = preds[mask, :4]
    filtered_cls = cls_ids[mask]
    filtered_confs = confs[mask]

    cx = filtered_boxes[:, 0]
    cy = filtered_boxes[:, 1]
    bw = filtered_boxes[:, 2]
    bh = filtered_boxes[:, 3]
    xyxy = np.stack([cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5], axis=1)

    detections: list[Detection] = []
    for cls_id in np.unique(filtered_cls):
        cls_mask = filtered_cls == cls_id
        cls_boxes = xyxy[cls_mask]
        cls_confs = filtered_confs[cls_mask]
        keep = _nms_boxes(cls_boxes, cls_confs, iou_thresh)
        cid = int(cls_id)
        label = CLASSES[cid] if 0 <= cid < num_classes else f"cls_{cid}"
        for idx in keep:
            norm_box = unletterbox_box(cls_boxes[idx], orig_w, orig_h, imgsz=imgsz)
            detections.append(
                Detection(
                    cls_id=cid,
                    label=label,
                    conf=float(cls_confs[idx]),
                    box=norm_box,
                )
            )

    detections.sort(key=lambda d: d.conf, reverse=True)
    return detections


class BaseStage1Engine(ABC):
    """Abstract interface for Stage 1 banknote detection."""

    model_name: str
    imgsz: int

    @abstractmethod
    def infer(
        self,
        bgr_img: np.ndarray,
        conf_thresh: float,
        iou_thresh: float = 0.45,
    ) -> tuple[list[Detection], float]:
        """Run detection on BGR frame, returning (detections, pure_model_ms)."""

    def close(self) -> None:
        """Release underlying model resources."""


class OnnxStage1Engine(BaseStage1Engine):
    """ONNXRuntime Stage 1 YOLOv8 engine (CPU/EP fallback & PC standalone testing)."""

    def __init__(self, onnx_path: str | Path, imgsz: int = 512) -> None:
        try:
            import onnxruntime as ort  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "onnxruntime is required for OnnxStage1Engine. Install with `pip install onnxruntime`."
            ) from exc

        path = Path(onnx_path)
        if not path.exists():
            raise FileNotFoundError(f"ONNX model not found: {path}")

        self.imgsz = int(imgsz)
        self.model_name = path.stem
        self._session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self._input_name = self._session.get_inputs()[0].name

    def infer(
        self,
        bgr_img: np.ndarray,
        conf_thresh: float,
        iou_thresh: float = 0.45,
    ) -> tuple[list[Detection], float]:
        orig_h, orig_w = bgr_img.shape[:2]
        nchw, _, _, _ = letterbox_rgb(bgr_img, imgsz=self.imgsz)

        t0 = time.perf_counter()
        outputs = self._session.run(None, {self._input_name: nchw})
        npu_ms = (time.perf_counter() - t0) * 1000.0

        dets = decode_yolov8_output(
            outputs[0],
            orig_w=orig_w,
            orig_h=orig_h,
            imgsz=self.imgsz,
            conf_thresh=conf_thresh,
            iou_thresh=iou_thresh,
        )
        return dets, npu_ms

    def close(self) -> None:
        self._session = None


class NpuStage1Engine(BaseStage1Engine):
    """TOPST AI-G EnlightSDK NPU engine via ctypes bridge (`libaig_npu.so`) + `net.so`."""

    MAX_DETS = 64

    def __init__(self, model_dir: str | Path, imgsz: int = 512, bridge_lib: str | Path | None = None) -> None:
        mdir = Path(model_dir)
        net_so = mdir / "net.so"
        if not mdir.exists() or not net_so.exists():
            raise FileNotFoundError(f"AI-G NPU model `net.so` not found in {mdir}")

        candidates = []
        if bridge_lib is not None:
            candidates.append(Path(bridge_lib))
        candidates.extend([mdir / "libaig_npu.so", Path(__file__).resolve().parent / "libaig_npu.so"])
        lib_path = next((p for p in candidates if p.exists()), None)
        if lib_path is None:
            raise RuntimeError(
                f"EnlightSDK C bridge `libaig_npu.so` not found (checked {[str(c) for c in candidates]})."
            )

        self.imgsz = int(imgsz)
        self.model_name = mdir.name
        self._lib = ctypes.CDLL(str(lib_path))
        self._configure_ctypes()
        self._ctx = self._lib.aig_npu_init(str(mdir).encode("utf-8"), ctypes.c_int(self.imgsz))
        if not self._ctx:
            raise RuntimeError(f"Failed to initialize EnlightSDK NPU context for {mdir}")

    def _configure_ctypes(self) -> None:
        self._lib.aig_npu_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
        self._lib.aig_npu_init.restype = ctypes.c_void_p

        self._lib.aig_npu_infer.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
        ]
        self._lib.aig_npu_infer.restype = ctypes.c_int

        self._lib.aig_npu_release.argtypes = [ctypes.c_void_p]
        self._lib.aig_npu_release.restype = None

    def infer(
        self,
        bgr_img: np.ndarray,
        conf_thresh: float,
        iou_thresh: float = 0.45,
    ) -> tuple[list[Detection], float]:
        orig_h, orig_w = bgr_img.shape[:2]
        rgb_contiguous = np.ascontiguousarray(bgr_img[:, :, ::-1], dtype=np.uint8)
        boxes_buf = np.zeros((self.MAX_DETS, 4), dtype=np.float32)
        cls_buf = np.zeros((self.MAX_DETS,), dtype=np.int32)
        conf_buf = np.zeros((self.MAX_DETS,), dtype=np.float32)

        t0 = time.perf_counter()
        count = int(
            self._lib.aig_npu_infer(
                self._ctx,
                rgb_contiguous.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_int(orig_w),
                ctypes.c_int(orig_h),
                ctypes.c_float(conf_thresh),
                ctypes.c_float(iou_thresh),
                boxes_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                cls_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                conf_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_int(self.MAX_DETS),
            )
        )
        npu_ms = (time.perf_counter() - t0) * 1000.0

        dets: list[Detection] = []
        for i in range(max(0, min(count, self.MAX_DETS))):
            cid = int(cls_buf[i])
            conf = float(conf_buf[i])
            if conf < conf_thresh:
                continue
            label = CLASSES[cid] if 0 <= cid < len(CLASSES) else f"cls_{cid}"
            norm_box = unletterbox_box(boxes_buf[i], orig_w, orig_h, imgsz=self.imgsz)
            dets.append(Detection(cls_id=cid, label=label, conf=conf, box=norm_box))
        dets.sort(key=lambda d: d.conf, reverse=True)
        return dets, npu_ms

    def close(self) -> None:
        if getattr(self, "_ctx", None):
            self._lib.aig_npu_release(self._ctx)
            self._ctx = None


class MockStage1Engine(BaseStage1Engine):
    """Deterministic mock Stage 1 engine for standalone testing without NPU hardware."""

    def __init__(
        self,
        imgsz: int = 512,
        model_name: str = "mock_yolov8n_imgsz512",
        provider: Callable[[np.ndarray], list[Detection]] | None = None,
        simulated_ms: float = 8.5,
    ) -> None:
        self.imgsz = int(imgsz)
        self.model_name = model_name
        self._provider = provider
        self._simulated_ms = float(simulated_ms)
        self._static_detections: list[Detection] = [
            Detection(cls_id=4, label="10000_F", conf=0.95, box=[0.25, 0.25, 0.75, 0.75])
        ]

    def set_detections(self, detections: list[Detection]) -> None:
        self._static_detections = list(detections)

    def infer(
        self,
        bgr_img: np.ndarray,
        conf_thresh: float,
        iou_thresh: float = 0.45,
    ) -> tuple[list[Detection], float]:
        if bgr_img is None or bgr_img.size == 0:
            return [], self._simulated_ms
        raw = self._provider(bgr_img) if self._provider is not None else self._static_detections
        filtered = [d for d in raw if d.conf >= conf_thresh]
        return filtered, self._simulated_ms


def create_engine(
    backend: str,
    model_dir: str,
    onnx_file: str,
    imgsz: int = 512,
) -> BaseStage1Engine:
    """Create a Stage 1 inference engine according to requested backend (`auto|npu|onnx|mock`)."""
    mode = backend.lower().strip()
    mdir = Path(model_dir)
    onnx_path = Path(onnx_file)
    if not onnx_path.is_absolute():
        candidate = mdir / onnx_path
        onnx_path = candidate if candidate.exists() else onnx_path

    if mode == "npu":
        return NpuStage1Engine(mdir, imgsz=imgsz)
    if mode == "onnx":
        return OnnxStage1Engine(onnx_path, imgsz=imgsz)
    if mode == "mock":
        return MockStage1Engine(imgsz=imgsz)
    if mode != "auto":
        raise ValueError(f"Unsupported backend: {backend}")

    if (mdir / "net.so").exists() and (
        (mdir / "libaig_npu.so").exists() or (Path(__file__).resolve().parent / "libaig_npu.so").exists()
    ):
        return NpuStage1Engine(mdir, imgsz=imgsz)
    if onnx_path.exists():
        return OnnxStage1Engine(onnx_path, imgsz=imgsz)
    return MockStage1Engine(imgsz=imgsz)
