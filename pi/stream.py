"""Serve a USB camera or evaluation photos on a shared MJPEG URL."""

import argparse
from urllib.parse import quote
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Condition, Thread
from time import monotonic, sleep

import cv2
import numpy as np


class LatestFrame:
    def __init__(self):
        self.changed = Condition()
        self.sequence = 0
        self.frame = None

    def publish(self, jpeg, sample_id, sample_name):
        with self.changed:
            self.sequence += 1
            self.frame = (self.sequence, jpeg, sample_id, sample_name)
            self.changed.notify_all()

    def wait_after(self, sequence):
        with self.changed:
            if self.changed.wait_for(lambda: self.sequence > sequence, timeout=5):
                return self.frame
            return None


def handler_for(frames):
    class StreamHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                page = b'<!doctype html><title>Banknote camera</title><img src="/stream.mjpg" alt="Banknote stream">'
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page)))
                self.end_headers()
                self.wfile.write(page)
                return

            if self.path != "/stream.mjpg":
                self.send_error(404)
                return

            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.connection.settimeout(5)
            sequence = 0

            try:
                while packet := frames.wait_after(sequence):
                    sequence, jpeg, sample_id, sample_name = packet

                    headers = [
                        "--frame",
                        "Content-Type: image/jpeg",
                        f"Content-Length: {len(jpeg)}",
                    ]

                    if sample_id is not None:
                        headers.append(f"X-Sample-Id: {sample_id}")

                    # Send original evaluation image filename
                    if sample_name is not None:
                        headers.append(f"X-Sample-Name: {quote(sample_name)}")

                    self.wfile.write(("\r\n".join(headers) + "\r\n\r\n").encode("ascii"))
                    self.wfile.write(jpeg)
                    self.wfile.write(b"\r\n")

            except (ConnectionError, TimeoutError):
                pass

    return StreamHandler


def load_photos(folder):
    paths = sorted(
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    if not paths:
        raise ValueError("No JPG or PNG files found in the photos directory.")

    photos = []

    for path in paths:
        data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        photo = cv2.imdecode(data, cv2.IMREAD_COLOR)

        if photo is None:
            raise ValueError(f"Cannot read photo: {path}")

        # Store image and original filename
        photos.append((photo, path.name))
        print(f"Sample {len(photos)}: {path.name}")

    return photos


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()

    source.add_argument("--camera", type=int, help="USB camera index (default: 0)")
    source.add_argument("--photos", type=Path, help="Directory of evaluation JPG or PNG files")

    parser.add_argument("--photo-seconds", type=float, default=3)
    parser.add_argument("--fps", type=int, default=15, help="Target stream frame rate (default: 15)")
    parser.add_argument("--port", type=int, default=8080)

    args = parser.parse_args()

    if args.photo_seconds <= 0:
        parser.error("--photo-seconds must be positive")

    if args.fps <= 0:
        parser.error("--fps must be positive")

    frame_interval = 1 / args.fps

    camera = None

    if args.photos is not None:
        photos = load_photos(args.photos)
    else:
        camera = cv2.VideoCapture(args.camera if args.camera is not None else 0)

        if not camera.isOpened():
            camera.release()
            parser.exit(1, "Could not open the USB camera. Check its connection or camera index.\n")

    frames = LatestFrame()

    try:
        with ThreadingHTTPServer(("0.0.0.0", args.port), handler_for(frames)) as server:
            worker = Thread(target=server.serve_forever, daemon=True)
            worker.start()

            print(f"Open http://<raspberry-pi-ip>:{args.port}/ on the same network.")

            start = monotonic()

            try:
                while True:
                    tick = monotonic()

                    if camera is None:
                        index = int((tick - start) / args.photo_seconds) % len(photos)

                        frame, sample_name = photos[index]
                        sample_id = index + 1

                    else:
                        ok, frame = camera.read()

                        if not ok:
                            raise RuntimeError("Could not read a frame from the camera.")

                        sample_id = None
                        sample_name = None

                    ok, jpeg = cv2.imencode(".jpg", frame)

                    if not ok:
                        raise RuntimeError("Could not encode a JPEG frame.")

                    frames.publish(jpeg.tobytes(), sample_id, sample_name)

                    sleep(max(0, frame_interval - (monotonic() - tick)))

            except KeyboardInterrupt:
                pass

            finally:
                server.shutdown()
                worker.join()

    finally:
        if camera is not None:
            camera.release()


if __name__ == "__main__":
    main() 
