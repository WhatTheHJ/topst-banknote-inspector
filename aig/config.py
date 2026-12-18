"""Configuration schema, constants, and loader for TOPST AI-G server (ICD v1.0)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1.0"

CLASSES: list[str] = [
    "1000_F",
    "1000_B",
    "5000_F",
    "5000_B",
    "10000_F",
    "10000_B",
    "50000_F",
    "50000_B",
]

CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(CLASSES)}

FACE_VALUES: dict[str, int] = {
    "1000_F": 1000,
    "1000_B": 1000,
    "5000_F": 5000,
    "5000_B": 5000,
    "10000_F": 10000,
    "10000_B": 10000,
    "50000_F": 50000,
    "50000_B": 50000,
}


@dataclass
class CameraParams:
    """Mutable per-camera detection and state-machine parameters."""

    conf: float = 0.60
    watch: list[str] = field(default_factory=lambda: list(CLASSES))
    zone: list[float] = field(default_factory=lambda: [0.0, 0.0, 1.0, 1.0])
    need: int = 3
    miss: int = 5

    def clone(self) -> "CameraParams":
        return CameraParams(
            conf=float(self.conf),
            watch=list(self.watch),
            zone=list(self.zone),
            need=int(self.need),
            miss=int(self.miss),
        )


@dataclass
class AigConfig:
    """Top-level AI-G server configuration matching ICD v1.0 config.example.json."""

    schema_version: str = SCHEMA_VERSION
    team: str = "team01"
    d3_ip: str = "10.10.16.101"
    mqtt_port: int = 1883
    aig_ip: str = "0.0.0.0"
    aig_stream_port: int = 5000
    cameras: list[str] = field(default_factory=lambda: ["cam1", "cam2"])
    stream_width: int = 640
    stream_height: int = 480
    stream_fps: int = 15
    stream_jpeg_quality: int = 85
    model_dir: str = "/home/root/aig_stage1_v8n_512/"
    onnx_file: str = "yolov8n_imgsz512_imgsz512_opset12.onnx"
    imgsz: int = 512
    iou: float = 0.45
    default_params: CameraParams = field(default_factory=CameraParams)

    # Runtime operational constants (ICD v1.0)
    cam_timeout_sec: float = 3.0
    status_interval_sec: float = 5.0
    frame_max_fps: float = 10.0
    frame_out_width: int = 480
    frame_out_height: int = 360
    frame_jpeg_quality: int = 60

    @property
    def client_id(self) -> str:
        return f"{self.team}-aig"

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "AigConfig":
        net = raw.get("network", {})
        stream = raw.get("stream", {})
        s1 = raw.get("stage1_aig", {})
        watch = [str(w) for w in s1.get("watch", CLASSES)]
        zone = [float(v) for v in s1.get("zone", [0.0, 0.0, 1.0, 1.0])]
        if len(zone) != 4:
            zone = [0.0, 0.0, 1.0, 1.0]

        params = CameraParams(
            conf=float(s1.get("conf", 0.60)),
            watch=watch,
            zone=zone,
            need=int(s1.get("need", 3)),
            miss=int(s1.get("miss", 5)),
        )
        return cls(
            schema_version=str(raw.get("schema_version", SCHEMA_VERSION)),
            team=str(raw.get("team", "team01")),
            d3_ip=str(net.get("d3_ip", "10.10.16.101")),
            mqtt_port=int(net.get("mqtt_port", 1883)),
            aig_ip=str(net.get("aig_ip", "0.0.0.0")),
            aig_stream_port=int(net.get("aig_stream_port", 5000)),
            cameras=[str(c) for c in raw.get("cameras", ["cam1", "cam2"])],
            stream_width=int(stream.get("width", 640)),
            stream_height=int(stream.get("height", 480)),
            stream_fps=int(stream.get("fps", 15)),
            stream_jpeg_quality=int(stream.get("jpeg_quality", 85)),
            model_dir=str(s1.get("model_dir", "/home/root/aig_stage1_v8n_512/")),
            onnx_file=str(s1.get("onnx_file", "yolov8n_imgsz512_imgsz512_opset12.onnx")),
            imgsz=int(s1.get("imgsz", 512)),
            iou=float(s1.get("iou", 0.45)),
            default_params=params,
        )

    @classmethod
    def load(cls, path: str | Path | None) -> "AigConfig":
        if path is None:
            return cls()
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Config file not found: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls.from_dict(data)
