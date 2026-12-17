"""Per-camera banknote enter/leave state machine and runtime stats (ICD Section 4.3)."""
from __future__ import annotations

import base64
import threading
import time
from collections import defaultdict, deque
from typing import Any

from .config import CLASS_TO_ID, CameraParams, SCHEMA_VERSION
from .inference import Detection


def _in_zone(box: list[float], zone: list[float]) -> bool:
    cx = (box[0] + box[2]) * 0.5
    cy = (box[1] + box[3]) * 0.5
    return zone[0] <= cx <= zone[2] and zone[1] <= cy <= zone[3]


class CameraStateMachine:
    """Tracks stable banknote presence (`enter`/`leave`), FPS, and dynamic params for one camera."""

    def __init__(self, cam: str, params: CameraParams) -> None:
        self.cam = cam
        self._lock = threading.Lock()
        self.params = params.clone()
        self.online = False
        self.present: dict[str, float] = {}  # label -> enter_ts
        self._hit_counts: dict[str, int] = defaultdict(int)
        self._miss_counts: dict[str, int] = defaultdict(int)
        self._event_seq = 0
        self._frame_times: deque[float] = deque(maxlen=30)
        self._infer_times_ms: deque[float] = deque(maxlen=30)
        self._last_frame_publish_ts = 0.0

    def _next_event_id(self, ts: float) -> str:
        self._event_seq += 1
        seq4 = ((self._event_seq - 1) % 9999) + 1
        return f"{self.cam}-{int(ts)}-{seq4:04d}"

    def _build_enter_event(
        self,
        best_det: Detection,
        count: int,
        ts: float,
        infer_ms: float,
        clean_jpeg_bytes: bytes,
    ) -> dict[str, Any]:
        conf_pct = int(round(float(best_det.conf) * 100.0))
        eid = f"{self._next_event_id(ts)}_{best_det.label}_{conf_pct}pct"
        return {
            "schema_version": SCHEMA_VERSION,
            "id": eid,
            "filename": f"{eid}.jpg",
            "cam": self.cam,
            "kind": "enter",
            "cls_id": int(best_det.cls_id),
            "label": str(best_det.label),
            "conf": round(float(best_det.conf), 3),
            "box": [float(v) for v in best_det.box],
            "count": int(count),
            "ts": round(float(ts), 3),
            "infer_ms": round(float(infer_ms), 1),
            "image": base64.b64encode(clean_jpeg_bytes).decode("ascii"),
        }

    def _build_leave_event(self, label: str, enter_ts: float, ts: float, infer_ms: float) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "id": self._next_event_id(ts),
            "cam": self.cam,
            "kind": "leave",
            "cls_id": CLASS_TO_ID.get(label, -1),
            "label": str(label),
            "dwell": round(max(0.0, float(ts) - float(enter_ts)), 1),
            "ts": round(float(ts), 3),
            "infer_ms": round(float(infer_ms), 1),
        }

    def get_params_snapshot(self) -> CameraParams:
        with self._lock:
            return self.params.clone()

    def apply_set(self, settings: dict[str, Any]) -> None:
        """Apply partial parameter update from `{team}/aig/cmd` `set` object."""
        with self._lock:
            if "conf" in settings:
                self.params.conf = max(0.01, min(0.99, float(settings["conf"])))
            if "watch" in settings and isinstance(settings["watch"], list):
                self.params.watch = [str(w) for w in settings["watch"]]
            if "zone" in settings and isinstance(settings["zone"], list) and len(settings["zone"]) == 4:
                self.params.zone = [float(v) for v in settings["zone"]]
            if "need" in settings:
                self.params.need = max(1, int(settings["need"]))
            if "miss" in settings:
                self.params.miss = max(1, int(settings["miss"]))

    def update(
        self,
        detections: list[Detection],
        ts: float,
        infer_ms: float,
        clean_jpeg_bytes: bytes,
        recv_mono: float | None = None,
    ) -> tuple[list[dict[str, Any]], bool]:
        """Advance state machine with a processed frame's detections.

        Returns `(emitted_events, status_changed)` where `status_changed` is True if
        `online` or `present` changed.
        """
        mono = time.monotonic() if recv_mono is None else recv_mono
        events: list[dict[str, Any]] = []
        with self._lock:
            prev_online = self.online
            prev_present = set(self.present.keys())

            self.online = True
            self._frame_times.append(mono)
            self._infer_times_ms.append(float(infer_ms))

            watch_set = set(self.params.watch)
            zone = self.params.zone
            conf_thresh = self.params.conf
            need = self.params.need
            miss = self.params.miss

            grouped: dict[str, list[Detection]] = defaultdict(list)
            for det in detections:
                if det.conf >= conf_thresh and det.label in watch_set and _in_zone(det.box, zone):
                    grouped[det.label].append(det)

            # Check present / newly detected classes
            for label, grp in grouped.items():
                grp.sort(key=lambda d: d.conf, reverse=True)
                self._miss_counts[label] = 0
                if label in self.present:
                    self._hit_counts[label] = 0
                else:
                    self._hit_counts[label] += 1
                    if self._hit_counts[label] >= need:
                        self._hit_counts[label] = 0
                        self.present[label] = float(ts)
                        events.append(
                            self._build_enter_event(
                                best_det=grp[0],
                                count=len(grp),
                                ts=ts,
                                infer_ms=infer_ms,
                                clean_jpeg_bytes=clean_jpeg_bytes,
                            )
                        )

            # Reset hit counts for absent non-present labels; increment miss counts for present labels
            for label in list(self._hit_counts.keys()):
                if label not in grouped:
                    self._hit_counts[label] = 0

            for label in list(self.present.keys()):
                if label not in grouped:
                    self._miss_counts[label] += 1
                    if self._miss_counts[label] >= miss:
                        enter_ts = self.present.pop(label)
                        self._miss_counts.pop(label, None)
                        events.append(self._build_leave_event(label, enter_ts, ts, infer_ms))

            status_changed = (not prev_online) or (set(self.present.keys()) != prev_present)
            return events, status_changed

    def force_capture(
        self,
        detections: list[Detection],
        ts: float,
        infer_ms: float,
        clean_jpeg_bytes: bytes,
    ) -> dict[str, Any] | None:
        """Emit an immediate `enter` event for manual `capture_now` command."""
        if not detections:
            return None
        with self._lock:
            watch_set = set(self.params.watch)
            zone = self.params.zone
            in_scope = [d for d in detections if d.label in watch_set and _in_zone(d.box, zone)]
            pool = in_scope if in_scope else detections
            best = max(pool, key=lambda d: d.conf)
            count = sum(1 for d in pool if d.label == best.label)
            if best.label not in self.present:
                self.present[best.label] = float(ts)
            self._hit_counts[best.label] = 0
            self._miss_counts[best.label] = 0
            return self._build_enter_event(
                best_det=best,
                count=count,
                ts=ts,
                infer_ms=infer_ms,
                clean_jpeg_bytes=clean_jpeg_bytes,
            )

    def mark_offline(self) -> bool:
        """Mark camera offline on 3.0s timeout. Returns True if online state transitioned True -> False."""
        with self._lock:
            if not self.online:
                return False
            self.online = False
            self._frame_times.clear()
            return True

    def should_publish_frame(self, max_fps: float = 10.0, now_mono: float | None = None) -> bool:
        """Throttle overlay JPEG publishing to <= max_fps."""
        now = time.monotonic() if now_mono is None else now_mono
        min_interval = 1.0 / max(1.0, max_fps)
        with self._lock:
            if (now - self._last_frame_publish_ts) >= min_interval:
                self._last_frame_publish_ts = now
                return True
            return False

    def build_status_payload(self, model_name: str, temp: float = 0.0, now: float | None = None) -> dict[str, Any]:
        """Build `{team}/{cam}/status` payload per ICD Section 4.3 (2)."""
        ts = time.time() if now is None else now
        with self._lock:
            fps = 0.0
            if self.online and len(self._frame_times) >= 2:
                span = self._frame_times[-1] - self._frame_times[0]
                if span > 0:
                    fps = (len(self._frame_times) - 1) / span
            avg_infer_ms = (
                sum(self._infer_times_ms) / len(self._infer_times_ms) if self._infer_times_ms else 0.0
            )
            return {
                "schema_version": SCHEMA_VERSION,
                "cam": self.cam,
                "online": bool(self.online),
                "fps": round(fps, 1),
                "infer_ms": round(avg_infer_ms, 1),
                "conf": round(float(self.params.conf), 2),
                "watch": list(self.params.watch),
                "zone": [float(v) for v in self.params.zone],
                "model": str(model_name),
                "present": sorted(self.present.keys()),
                "temp": round(float(temp), 1),
                "ts": round(float(ts), 3),
            }
