"""TOPST AI-G resident inference server entrypoint (ICD v1.0)."""
from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import AigConfig, SCHEMA_VERSION
from .inference import BaseStage1Engine, Detection, create_engine
from .mqtt_client import AigMqttClient, BaseMqttPublisher, NullMqttClient
from .preprocess import render_overlay_jpeg
from .state_machine import CameraStateMachine
from .stream_server import FrameSlot, TcpStreamServer

LOGGER = logging.getLogger("aig.server")


def read_soc_temp_c() -> float:
    """Read Linux thermal zone temperature in Celsius; returns 0.0 when unsupported."""
    thermal = Path("/sys/class/thermal/thermal_zone0/temp")
    try:
        if thermal.exists():
            raw = thermal.read_text(encoding="utf-8").strip()
            val = float(raw)
            return round(val / 1000.0 if val > 200.0 else val, 1)
    except OSError:
        pass
    except ValueError:
        pass
    return 0.0


class AigServer:
    """Orchestrates TCP stream ingestion, Stage 1 inference, state machine, and MQTT publishing."""

    def __init__(
        self,
        config: AigConfig,
        engine: BaseStage1Engine,
        mqtt_client: BaseMqttPublisher | None = None,
        stream_server: TcpStreamServer | None = None,
        enable_det: bool = True,
    ) -> None:
        self.config = config
        self._engine_lock = threading.Lock()
        self._engine = engine
        self._enable_det = enable_det

        self.stream = stream_server or TcpStreamServer(host="0.0.0.0", port=config.aig_stream_port)
        self.mqtt = mqtt_client or AigMqttClient(
            team=config.team,
            broker_host=config.d3_ip,
            broker_port=config.mqtt_port,
            on_cmd=self.handle_cmd,
        )

        self._cams_lock = threading.Lock()
        self._cameras: dict[str, CameraStateMachine] = {
            cam: CameraStateMachine(cam, config.default_params) for cam in config.cameras
        }
        self._latest_context: dict[str, tuple[FrameSlot, list[Detection], float]] = {}
        self._npu_times_ms: deque[float] = deque(maxlen=50)

        self._stop_event = threading.Event()
        self._infer_thread: threading.Thread | None = None
        self._monitor_thread: threading.Thread | None = None

    def _get_or_create_camera(self, cam: str) -> CameraStateMachine:
        with self._cams_lock:
            sm = self._cameras.get(cam)
            if sm is None:
                sm = CameraStateMachine(cam, self.config.default_params)
                self._cameras[cam] = sm
            return sm

    def _all_cameras(self) -> list[CameraStateMachine]:
        with self._cams_lock:
            return list(self._cameras.values())

    def _get_model_info(self) -> tuple[str, int]:
        with self._engine_lock:
            return self._engine.model_name, self._engine.imgsz

    def start(self) -> None:
        """Start TCP stream server, MQTT client, inference loop, and monitor loop."""
        self._stop_event.clear()
        self.mqtt.connect()
        self.stream.start()

        self._infer_thread = threading.Thread(target=self._infer_loop, name="aig-infer", daemon=True)
        self._monitor_thread = threading.Thread(target=self._monitor_loop, name="aig-monitor", daemon=True)
        self._infer_thread.start()
        self._monitor_thread.start()

        self.publish_aig_status()
        LOGGER.info("AigServer started (team=%s, stream_port=%d, mqtt=%s:%d)",
                    self.config.team, self.stream.bound_port, self.config.d3_ip, self.config.mqtt_port)

    def stop(self) -> None:
        """Gracefully stop workers, TCP server, and MQTT client."""
        self._stop_event.set()
        self.stream.stop()
        if self._infer_thread is not None:
            self._infer_thread.join(timeout=2.0)
        if self._monitor_thread is not None:
            self._monitor_thread.join(timeout=2.0)
        self.mqtt.stop()
        with self._engine_lock:
            self._engine.close()
        LOGGER.info("AigServer stopped")

    def process_slot(self, slot: FrameSlot) -> None:
        """Decode, infer, update state machine, and publish MQTT messages for one latest frame."""
        t_start = time.perf_counter()
        arr = np.frombuffer(slot.jpeg_bytes, dtype=np.uint8)
        bgr_img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr_img is None or bgr_img.size == 0:
            LOGGER.warning("Failed to decode JPEG from %s seq=%d; dropping frame", slot.cam, slot.seq)
            return

        sm = self._get_or_create_camera(slot.cam)
        params = sm.get_params_snapshot()

        with self._engine_lock:
            dets, npu_ms = self._engine.infer(bgr_img, conf_thresh=params.conf, iou_thresh=self.config.iou)
            model_name = self._engine.model_name

        infer_ms = (time.perf_counter() - t_start) * 1000.0
        self._npu_times_ms.append(float(npu_ms))

        with self._cams_lock:
            self._latest_context[slot.cam] = (slot, dets, infer_ms)

        events, status_changed = sm.update(
            detections=dets,
            ts=slot.ts,
            infer_ms=infer_ms,
            clean_jpeg_bytes=slot.jpeg_bytes,
        )

        for ev in events:
            self.mqtt.publish_event(slot.cam, ev)

        if self._enable_det:
            det_payload = {
                "schema_version": SCHEMA_VERSION,
                "cam": slot.cam,
                "seq": slot.seq,
                "ts": round(float(slot.ts), 3),
                "infer_ms": round(infer_ms, 1),
                "detections": [d.to_dict() for d in dets],
            }
            self.mqtt.publish_det(slot.cam, det_payload)

        if sm.should_publish_frame(max_fps=self.config.frame_max_fps):
            overlay_jpeg = render_overlay_jpeg(
                bgr_img=bgr_img,
                detections=dets,
                zone=params.zone,
                infer_ms=infer_ms,
                out_size=(self.config.frame_out_width, self.config.frame_out_height),
                quality=self.config.frame_jpeg_quality,
            )
            self.mqtt.publish_frame(slot.cam, overlay_jpeg)

        if status_changed:
            temp = read_soc_temp_c()
            self.mqtt.publish_cam_status(slot.cam, sm.build_status_payload(model_name, temp=temp))

    def _infer_loop(self) -> None:
        while not self._stop_event.is_set():
            slot = self.stream.pop_latest_frame(timeout=0.2)
            if slot is None:
                continue
            try:
                self.process_slot(slot)
            except Exception:
                LOGGER.exception("Error processing frame from %s seq=%d", slot.cam, slot.seq)

    def check_timeouts_and_publish(self, now: float | None = None, force_heartbeat: bool = False) -> None:
        """Check 3.0s camera frame timeout and optionally publish periodic status."""
        ref = time.time() if now is None else now
        model_name, _ = self._get_model_info()
        temp = read_soc_temp_c()

        for sm in self._all_cameras():
            last_ts = self.stream.get_last_recv_ts(sm.cam)
            timed_out = last_ts is not None and (ref - last_ts) >= self.config.cam_timeout_sec
            transitioned = sm.mark_offline() if timed_out else False
            if transitioned or force_heartbeat:
                self.mqtt.publish_cam_status(sm.cam, sm.build_status_payload(model_name, temp=temp, now=ref))

        if force_heartbeat:
            self.publish_aig_status(now=ref, temp=temp)

    def publish_aig_status(self, now: float | None = None, temp: float | None = None) -> None:
        ref = time.time() if now is None else now
        soc_temp = read_soc_temp_c() if temp is None else temp
        model_name, imgsz = self._get_model_info()
        avg_npu_ms = sum(self._npu_times_ms) / len(self._npu_times_ms) if self._npu_times_ms else 0.0
        active_cams = [sm.cam for sm in self._all_cameras() if sm.online]

        payload = {
            "schema_version": SCHEMA_VERSION,
            "online": True,
            "model": model_name,
            "imgsz": imgsz,
            "npu_ms": round(avg_npu_ms, 1),
            "temp": round(float(soc_temp), 1),
            "cams": active_cams,
            "ts": round(float(ref), 3),
        }
        self.mqtt.publish_aig_status(payload)

    def _monitor_loop(self) -> None:
        last_hb = time.monotonic()
        while not self._stop_event.wait(0.5):
            now_mono = time.monotonic()
            force_hb = (now_mono - last_hb) >= self.config.status_interval_sec
            if force_hb:
                last_hb = now_mono
            try:
                self.check_timeouts_and_publish(force_heartbeat=force_hb)
            except Exception:
                LOGGER.exception("Error in monitor loop")

    def handle_cmd(self, cmd: dict[str, Any]) -> None:
        """Process `{team}/aig/cmd` command messages (`set`, `capture_now`, `reload_model`)."""
        target = str(cmd.get("target", "all"))
        cams = self._all_cameras() if target == "all" else [self._get_or_create_camera(target)]
        model_name, _ = self._get_model_info()
        temp = read_soc_temp_c()

        settings = cmd.get("set")
        if isinstance(settings, dict):
            if target == "all":
                # Keep default_params updated for cameras connecting later
                temp_sm = CameraStateMachine("_default", self.config.default_params)
                temp_sm.apply_set(settings)
                self.config.default_params = temp_sm.get_params_snapshot()
            for sm in cams:
                sm.apply_set(settings)
                self.mqtt.publish_cam_status(sm.cam, sm.build_status_payload(model_name, temp=temp))
            LOGGER.info("Applied cmd.set to %s: %s", target, settings)

        if cmd.get("capture_now"):
            for sm in cams:
                with self._cams_lock:
                    ctx = self._latest_context.get(sm.cam)
                if ctx is None:
                    LOGGER.warning("capture_now requested for %s but no frame buffered yet", sm.cam)
                    continue
                slot, dets, infer_ms = ctx
                ev = sm.force_capture(dets, ts=slot.ts, infer_ms=infer_ms, clean_jpeg_bytes=slot.jpeg_bytes)
                if ev is not None:
                    self.mqtt.publish_event(sm.cam, ev)
                    self.mqtt.publish_cam_status(sm.cam, sm.build_status_payload(model_name, temp=temp))
                    LOGGER.info("capture_now emitted enter for %s: %s", sm.cam, ev["id"])

        reload_path = cmd.get("reload_model")
        if isinstance(reload_path, str) and reload_path.strip():
            self._reload_model(reload_path.strip())

    def _reload_model(self, model_path: str) -> None:
        p = Path(model_path)
        backend = "npu" if (p / "net.so").exists() else ("onnx" if p.suffix == ".onnx" else "auto")
        model_dir = str(p if p.is_dir() else p.parent)
        onnx_file = str(p if p.is_file() else self.config.onnx_file)
        try:
            new_engine = create_engine(backend=backend, model_dir=model_dir, onnx_file=onnx_file, imgsz=self.config.imgsz)
        except Exception as exc:
            LOGGER.error("Failed to reload model from %s: %s", model_path, exc)
            return

        with self._engine_lock:
            old_engine = self._engine
            self._engine = new_engine
        try:
            old_engine.close()
        except Exception:
            pass
        self.publish_aig_status()
        LOGGER.info("Reloaded Stage 1 model from %s (%s)", model_path, new_engine.model_name)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="TOPST AI-G Resident Inference Server (ICD v1.0)")
    ap.add_argument("--config", type=str, default=str(Path(__file__).with_name("config.example.json")), help="Path to JSON config")
    ap.add_argument("--backend", choices=["auto", "npu", "onnx", "mock"], default="auto", help="Stage 1 inference backend")
    ap.add_argument("--no-mqtt", action="store_true", help="Run without connecting to MQTT broker (dry-run)")
    ap.add_argument("--no-det", action="store_true", help="Disable publishing per-frame {team}/{cam}/det messages")
    ap.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    cfg = AigConfig.load(args.config)
    engine = create_engine(
        backend=args.backend,
        model_dir=cfg.model_dir,
        onnx_file=cfg.onnx_file,
        imgsz=cfg.imgsz,
    )
    server = AigServer(
        config=cfg,
        engine=engine,
        mqtt_client=NullMqttClient() if args.no_mqtt else None,
        enable_det=not args.no_det,
    )

    stop_sig = threading.Event()

    def _on_sig(signum: int, frame: Any) -> None:
        LOGGER.info("Signal %d received, shutting down...", signum)
        stop_sig.set()

    signal.signal(signal.SIGINT, _on_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _on_sig)

    server.start()
    try:
        while not stop_sig.wait(0.5):
            pass
    finally:
        server.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
