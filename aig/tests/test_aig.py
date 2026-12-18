"""Unit and integration tests for TOPST AI-G server (ICD v1.0)."""
from __future__ import annotations

import base64
import json
import re
import socket
import struct
import time
import unittest
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from aig.aig_server import AigServer
from aig.config import AigConfig, CLASSES, CameraParams, SCHEMA_VERSION
from aig.inference import Detection, MockStage1Engine, decode_yolov8_output
from aig.mqtt_client import BaseMqttPublisher
from aig.preprocess import letterbox_rgb, render_overlay_jpeg, unletterbox_box
from aig.state_machine import CameraStateMachine
from aig.stream_server import MAGIC, PREFIX_STRUCT, TcpStreamServer


def _make_sample_jpeg(width: int = 640, height: int = 480, color: tuple[int, int, int] = (200, 210, 200)) -> bytes:
    img = np.full((height, width, 3), color, dtype=np.uint8)
    cv2.rectangle(img, (160, 120), (480, 360), (60, 140, 80), -1)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    assert ok
    return enc.tobytes()


def _pack_mndt_packet(cam: str, seq: int, ts: float, w: int, h: int, jpeg_bytes: bytes) -> bytes:
    hdr = json.dumps(
        {"cam": cam, "seq": seq, "ts": ts, "w": w, "h": h, "jpeg_len": len(jpeg_bytes)},
        separators=(",", ":"),
    ).encode("utf-8")
    return PREFIX_STRUCT.pack(MAGIC, len(hdr)) + hdr + jpeg_bytes


class FakeMqttClient(BaseMqttPublisher):
    """In-memory MQTT recorder for integration tests."""

    def __init__(self) -> None:
        self.connected = False
        self.aig_statuses: list[dict[str, Any]] = []
        self.cam_statuses: list[tuple[str, dict[str, Any]]] = []
        self.frames: list[tuple[str, bytes]] = []
        self.dets: list[tuple[str, dict[str, Any]]] = []
        self.events: list[tuple[str, dict[str, Any]]] = []

    def connect(self) -> None:
        self.connected = True

    def stop(self) -> None:
        self.connected = False

    def publish_aig_status(self, payload: dict[str, Any]) -> None:
        self.aig_statuses.append(payload)

    def publish_cam_status(self, cam: str, payload: dict[str, Any]) -> None:
        self.cam_statuses.append((cam, payload))

    def publish_frame(self, cam: str, jpeg_bytes: bytes) -> None:
        self.frames.append((cam, jpeg_bytes))

    def publish_det(self, cam: str, payload: dict[str, Any]) -> None:
        self.dets.append((cam, payload))

    def publish_event(self, cam: str, payload: dict[str, Any]) -> None:
        self.events.append((cam, payload))


class TestPreprocessAndInference(unittest.TestCase):
    def test_unletterbox_icd_section_5_3_example(self) -> None:
        # 640x480 -> 512x512: r=0.8, pad_x=0, pad_y=64
        # [128, 160, 384, 352] -> [0.25, 0.25, 0.75, 0.75]
        box = unletterbox_box([128.0, 160.0, 384.0, 352.0], orig_w=640, orig_h=480, imgsz=512)
        self.assertEqual(box, [0.25, 0.25, 0.75, 0.75])

    def test_unletterbox_clips_to_unit_bounds(self) -> None:
        box = unletterbox_box([-20.0, 0.0, 600.0, 600.0], orig_w=640, orig_h=480, imgsz=512)
        self.assertEqual(box, [0.0, 0.0, 1.0, 1.0])

    def test_letterbox_rgb_shape_dtype_and_padding(self) -> None:
        bgr = np.zeros((480, 640, 3), dtype=np.uint8)
        bgr[:, :] = (255, 0, 0)  # Blue in BGR -> (0, 0, 255) in RGB
        tensor, r, pad_x, pad_y = letterbox_rgb(bgr, imgsz=512)
        self.assertEqual(tensor.shape, (1, 3, 512, 512))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertAlmostEqual(r, 0.8, places=5)
        self.assertAlmostEqual(pad_x, 0.0, places=5)
        self.assertAlmostEqual(pad_y, 64.0, places=5)
        # Top border row is gray padding 114/255
        self.assertAlmostEqual(float(tensor[0, 0, 0, 0]), 114.0 / 255.0, places=4)
        # Center pixel is pure blue in RGB -> R=0, G=0, B=1
        self.assertAlmostEqual(float(tensor[0, 0, 256, 256]), 0.0, places=4)
        self.assertAlmostEqual(float(tensor[0, 2, 256, 256]), 1.0, places=4)

    def test_render_overlay_preserves_input_and_outputs_480x360(self) -> None:
        orig = np.full((480, 640, 3), 128, dtype=np.uint8)
        snapshot = orig.copy()
        det = Detection(cls_id=4, label="10000_F", conf=0.95, box=[0.25, 0.25, 0.75, 0.75])
        jpeg = render_overlay_jpeg(orig, [det], [0.0, 0.0, 1.0, 1.0], infer_ms=9.5)
        np.testing.assert_array_equal(orig, snapshot)
        decoded = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertIsNotNone(decoded)
        self.assertEqual(decoded.shape, (360, 480, 3))

    def test_decode_yolov8_output_with_nms(self) -> None:
        # 3 predictions: two overlapping 10000_F (cls 4), one low-conf 5000_B (cls 3)
        raw = np.zeros((1, 4 + len(CLASSES), 3), dtype=np.float32)
        # Pred 0: center (256, 256), size (256, 192) -> [128, 160, 384, 352]
        raw[0, 0:4, 0] = [256.0, 256.0, 256.0, 192.0]
        raw[0, 4 + 4, 0] = 0.92
        # Pred 1: nearly identical box, lower conf -> should be suppressed by NMS
        raw[0, 0:4, 1] = [258.0, 257.0, 254.0, 190.0]
        raw[0, 4 + 4, 1] = 0.75
        # Pred 2: below conf threshold 0.60
        raw[0, 0:4, 2] = [100.0, 100.0, 50.0, 50.0]
        raw[0, 4 + 3, 2] = 0.40

        dets = decode_yolov8_output(raw, orig_w=640, orig_h=480, imgsz=512, conf_thresh=0.60, iou_thresh=0.45)
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0].label, "10000_F")
        self.assertAlmostEqual(dets[0].conf, 0.92, places=3)
        self.assertEqual(dets[0].box, [0.25, 0.25, 0.75, 0.75])


class TestStreamServer(unittest.TestCase):
    def test_one_slot_overwrite_and_bad_packet_isolation(self) -> None:
        server = TcpStreamServer(host="127.0.0.1", port=0)
        server.start()
        try:
            port = server.bound_port
            jpeg = _make_sample_jpeg()

            # Bad client sends invalid magic; must not crash server
            with socket.create_connection(("127.0.0.1", port), timeout=2.0) as bad_sock:
                bad_sock.sendall(struct.pack("!4sI", b"XXXX", 10) + b"0123456789")

            # Valid client sends 5 frames rapidly before worker pops -> only seq 4 remains
            with socket.create_connection(("127.0.0.1", port), timeout=2.0) as good_sock:
                for seq in range(5):
                    good_sock.sendall(_pack_mndt_packet("cam1", seq, 1734150000.0 + seq, 640, 480, jpeg))
                time.sleep(0.15)
                slot = server.pop_latest_frame(timeout=1.0)
                self.assertIsNotNone(slot)
                assert slot is not None
                self.assertEqual(slot.cam, "cam1")
                self.assertEqual(slot.seq, 4)
                self.assertEqual(slot.jpeg_bytes, jpeg)
                self.assertIsNone(server.pop_latest_frame(timeout=0.05))
        finally:
            server.stop()

    def test_round_robin_across_two_cameras(self) -> None:
        server = TcpStreamServer(host="127.0.0.1", port=0)
        server.start()
        try:
            port = server.bound_port
            jpeg = _make_sample_jpeg()
            with (
                socket.create_connection(("127.0.0.1", port), timeout=2.0) as s1,
                socket.create_connection(("127.0.0.1", port), timeout=2.0) as s2,
            ):
                s1.sendall(_pack_mndt_packet("cam1", 10, 100.0, 640, 480, jpeg))
                s2.sendall(_pack_mndt_packet("cam2", 20, 100.0, 640, 480, jpeg))
                time.sleep(0.15)
                popped = {server.pop_latest_frame(1.0).cam, server.pop_latest_frame(1.0).cam}
                self.assertEqual(popped, {"cam1", "cam2"})
        finally:
            server.stop()


class TestStateMachine(unittest.TestCase):
    def test_enter_leave_lifecycle_and_clean_image(self) -> None:
        sm = CameraStateMachine("cam1", CameraParams(conf=0.60, need=3, miss=5))
        clean_jpeg = _make_sample_jpeg()
        dets = [
            Detection(cls_id=4, label="10000_F", conf=0.81, box=[0.1, 0.1, 0.3, 0.3]),
            Detection(cls_id=4, label="10000_F", conf=0.94, box=[0.25, 0.25, 0.75, 0.75]),
        ]

        # Frames 1 & 2: below need=3
        for i in range(2):
            evs, changed = sm.update(dets, ts=1734150001.0 + i * 0.1, infer_ms=10.5, clean_jpeg_bytes=clean_jpeg)
            self.assertEqual(evs, [])
            self.assertEqual(changed, i == 0)  # online transitioned on first frame

        # Frame 3: enter emitted
        evs, changed = sm.update(dets, ts=1734150001.24, infer_ms=11.2, clean_jpeg_bytes=clean_jpeg)
        self.assertTrue(changed)
        self.assertEqual(len(evs), 1)
        ev = evs[0]
        self.assertEqual(ev["schema_version"], SCHEMA_VERSION)
        self.assertRegex(ev["id"], r"^cam1-1734150001-\d{4}_10000_F_94pct$")
        self.assertEqual(ev["filename"], f"{ev['id']}.jpg")
        self.assertEqual(ev["kind"], "enter")
        self.assertEqual(ev["cls_id"], 4)
        self.assertEqual(ev["label"], "10000_F")
        self.assertAlmostEqual(ev["conf"], 0.94, places=3)
        self.assertEqual(ev["box"], [0.25, 0.25, 0.75, 0.75])
        self.assertEqual(ev["count"], 2)
        self.assertEqual(base64.b64decode(ev["image"]), clean_jpeg)

        # 4 empty frames -> no leave yet
        for i in range(4):
            evs, _ = sm.update([], ts=1734150005.0 + i * 0.1, infer_ms=9.0, clean_jpeg_bytes=clean_jpeg)
            self.assertEqual(evs, [])

        # 5th empty frame -> leave emitted
        evs, changed = sm.update([], ts=1734150006.04, infer_ms=10.9, clean_jpeg_bytes=clean_jpeg)
        self.assertTrue(changed)
        self.assertEqual(len(evs), 1)
        leave = evs[0]
        self.assertEqual(leave["kind"], "leave")
        self.assertEqual(leave["label"], "10000_F")
        self.assertAlmostEqual(leave["dwell"], 4.8, places=1)
        self.assertNotIn("image", leave)
        self.assertNotIn("box", leave)
        self.assertNotIn("conf", leave)

    def test_apply_set_and_force_capture(self) -> None:
        sm = CameraStateMachine("cam2", CameraParams())
        sm.apply_set({"conf": 0.75, "need": 2, "miss": 4, "zone": [0.1, 0.1, 0.9, 0.9], "watch": ["50000_F"]})
        p = sm.get_params_snapshot()
        self.assertAlmostEqual(p.conf, 0.75)
        self.assertEqual(p.need, 2)
        self.assertEqual(p.miss, 4)
        self.assertEqual(p.zone, [0.1, 0.1, 0.9, 0.9])
        self.assertEqual(p.watch, ["50000_F"])

        clean_jpeg = _make_sample_jpeg()
        dets = [Detection(cls_id=6, label="50000_F", conf=0.88, box=[0.2, 0.2, 0.8, 0.8])]
        ev = sm.force_capture(dets, ts=1734150010.5, infer_ms=8.2, clean_jpeg_bytes=clean_jpeg)
        self.assertIsNotNone(ev)
        assert ev is not None
        self.assertEqual(ev["kind"], "enter")
        self.assertEqual(ev["label"], "50000_F")
        self.assertEqual(base64.b64decode(ev["image"]), clean_jpeg)


class TestAigServerIntegration(unittest.TestCase):
    def test_end_to_end_stream_to_mqtt_cmd_and_timeout(self) -> None:
        cfg = AigConfig.load(Path(__file__).resolve().parents[1] / "config.example.json")
        cfg.aig_stream_port = 0
        cfg.default_params.need = 3
        cfg.default_params.miss = 5

        fake_mqtt = FakeMqttClient()
        engine = MockStage1Engine(imgsz=512)
        stream = TcpStreamServer(host="127.0.0.1", port=0)
        server = AigServer(config=cfg, engine=engine, mqtt_client=fake_mqtt, stream_server=stream)
        server.start()
        try:
            port = stream.bound_port
            clean_jpeg = _make_sample_jpeg()
            with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
                for seq in range(3):
                    sock.sendall(_pack_mndt_packet("cam1", seq, 1734150000.0 + seq * 0.2, 640, 480, clean_jpeg))
                    time.sleep(0.12)  # Exceed 100ms frame throttle & let worker pop each frame

                # Wait briefly for worker thread to process frame 2
                deadline = time.monotonic() + 2.0
                while len(fake_mqtt.events) < 1 and time.monotonic() < deadline:
                    time.sleep(0.02)

            self.assertGreaterEqual(len(fake_mqtt.events), 1)
            cam, ev = fake_mqtt.events[0]
            self.assertEqual(cam, "cam1")
            self.assertEqual(ev["kind"], "enter")
            self.assertEqual(base64.b64decode(ev["image"]), clean_jpeg)

            # Frame topic should be 480x360 JPEG
            self.assertGreaterEqual(len(fake_mqtt.frames), 1)
            f_cam, frame_bytes = fake_mqtt.frames[0]
            self.assertEqual(f_cam, "cam1")
            decoded_overlay = cv2.imdecode(np.frombuffer(frame_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(decoded_overlay.shape, (360, 480, 3))

            # Det topic populated
            self.assertGreaterEqual(len(fake_mqtt.dets), 1)
            self.assertEqual(fake_mqtt.dets[0][1]["detections"][0]["label"], "10000_F")

            # Command: set + capture_now
            server.handle_cmd({"target": "cam1", "set": {"conf": 0.72, "need": 2}})
            self.assertEqual(fake_mqtt.cam_statuses[-1][1]["conf"], 0.72)

            prev_events = len(fake_mqtt.events)
            server.handle_cmd({"target": "cam1", "capture_now": True})
            self.assertEqual(len(fake_mqtt.events), prev_events + 1)
            self.assertEqual(fake_mqtt.events[-1][1]["kind"], "enter")

            # 3.0s camera timeout -> online=false
            last_ts = stream.get_last_recv_ts("cam1")
            assert last_ts is not None
            server.check_timeouts_and_publish(now=last_ts + 3.1, force_heartbeat=False)
            last_cam, last_status = fake_mqtt.cam_statuses[-1]
            self.assertEqual(last_cam, "cam1")
            self.assertFalse(last_status["online"])
        finally:
            server.stop()

    def test_cmd_set_conf_filters_inference(self) -> None:
        cfg = AigConfig.load(Path(__file__).resolve().parents[1] / "config.example.json")
        cfg.aig_stream_port = 0
        fake_mqtt = FakeMqttClient()
        engine = MockStage1Engine(imgsz=512)
        stream = TcpStreamServer(host="127.0.0.1", port=0)
        server = AigServer(config=cfg, engine=engine, mqtt_client=fake_mqtt, stream_server=stream)

        from aig.stream_server import FrameSlot

        clean_jpeg = _make_sample_jpeg()
        server.process_slot(FrameSlot(cam="cam1", seq=1, ts=1734150000.0, w=640, h=480, jpeg_bytes=clean_jpeg, recv_ts=1734150000.0))
        self.assertEqual(len(fake_mqtt.dets[-1][1]["detections"]), 1)

        server.handle_cmd({"schema_version": "1.0", "target": "all", "set": {"conf": 0.98}})
        self.assertAlmostEqual(server.config.default_params.conf, 0.98)
        self.assertTrue(any(p["conf"] == 0.98 for _, p in fake_mqtt.cam_statuses))

        server.process_slot(FrameSlot(cam="cam1", seq=2, ts=1734150000.2, w=640, h=480, jpeg_bytes=clean_jpeg, recv_ts=1734150000.2))
        self.assertEqual(fake_mqtt.dets[-1][1]["detections"], [])


if __name__ == "__main__":
    unittest.main()
