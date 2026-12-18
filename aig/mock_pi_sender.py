"""Standalone Pi 5 TCP binary stream simulator for AI-G verification (ICD Section 3.5 & 8.1)."""
from __future__ import annotations

import argparse
import json
import socket
import struct
import threading
import time
from pathlib import Path

import cv2
import numpy as np

MAGIC = b"MNDT"
PREFIX_STRUCT = struct.Struct("!4sI")


def _build_synthetic_frames(width: int, height: int) -> list[bytes]:
    frames: list[bytes] = []
    for idx in range(3):
        img = np.full((height, width, 3), 235, dtype=np.uint8)
        # Draw a banknote-like green rectangle in the center
        x1, y1, x2, y2 = int(width * 0.25), int(height * 0.25), int(width * 0.75), int(height * 0.75)
        cv2.rectangle(img, (x1, y1), (x2, y2), (120, 175, 115), -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), (50, 90, 50), 2)
        cv2.putText(img, f"10000 TEST #{idx}", (x1 + 20, (y1 + y2) // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 50, 30), 2)
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ok:
            frames.append(enc.tobytes())
    return frames


def _load_jpeg_frames(source: str | None, width: int, height: int, quality: int) -> list[bytes]:
    if not source:
        return _build_synthetic_frames(width, height)

    p = Path(source)
    paths = sorted(p.glob("*.jpg")) + sorted(p.glob("*.png")) if p.is_dir() else [p]
    frames: list[bytes] = []
    for img_path in paths:
        raw = np.fromfile(str(img_path), dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if img is None:
            continue
        if (img.shape[1], img.shape[0]) != (width, height):
            img = cv2.resize(img, (width, height), interpolation=cv2.INTER_LINEAR)
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            frames.append(enc.tobytes())
    if not frames:
        raise FileNotFoundError(f"No readable images found at {source}")
    return frames


def send_camera_loop(
    host: str,
    port: int,
    cam_name: str,
    jpegs: list[bytes],
    width: int,
    height: int,
    fps: float,
    stop_event: threading.Event,
) -> None:
    seq = 0
    backoff = 1.0
    period = 1.0 / max(1.0, fps)

    while not stop_event.is_set():
        try:
            with socket.create_connection((host, port), timeout=5.0) as sock:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                backoff = 1.0
                print(f"[{cam_name}] connected to {host}:{port}")
                while not stop_event.is_set():
                    t0 = time.time()
                    jpeg = jpegs[seq % len(jpegs)]
                    hdr = json.dumps(
                        {
                            "cam": cam_name,
                            "seq": seq,
                            "ts": round(t0, 3),
                            "w": width,
                            "h": height,
                            "jpeg_len": len(jpeg),
                        },
                        separators=(",", ":"),
                    ).encode("utf-8")
                    sock.sendall(PREFIX_STRUCT.pack(MAGIC, len(hdr)) + hdr + jpeg)
                    seq += 1
                    dt = time.time() - t0
                    if dt < period:
                        stop_event.wait(period - dt)
        except OSError as exc:
            print(f"[{cam_name}] connection error: {exc}; retrying in {backoff:.1f}s")
            stop_event.wait(backoff)
            backoff = min(backoff * 2.0, 5.0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Mock Pi 5 TCP Binary Stream Sender (ICD v1.0)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--cams", nargs="+", default=["cam1", "cam2"])
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--quality", type=int, default=85)
    ap.add_argument("--source", default=None, help="Optional image file or folder; uses synthetic image if omitted")
    ap.add_argument("--duration", type=float, default=0.0, help="Stop automatically after N seconds (0=forever)")
    args = ap.parse_args(argv)

    jpegs = _load_jpeg_frames(args.source, args.width, args.height, args.quality)
    stop_event = threading.Event()
    threads = [
        threading.Thread(
            target=send_camera_loop,
            args=(args.host, args.port, cam, jpegs, args.width, args.height, args.fps, stop_event),
            daemon=True,
        )
        for cam in args.cams
    ]
    for t in threads:
        t.start()

    try:
        if args.duration > 0:
            stop_event.wait(args.duration)
        else:
            while not stop_event.wait(0.5):
                pass
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        for t in threads:
            t.join(timeout=1.5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
