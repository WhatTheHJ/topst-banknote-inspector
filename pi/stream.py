Connecting to 10.10.16.131:5000...
Connection error: [Errno 113] No route to host
Retrying in 1.0 seconds
Connecting to 10.10.16.131:5000...
Connection error: [Errno 113] No route to host
Retrying in 2.0 seconds
Connecting to 10.10.16.131:5000...
Connection error: [Errno 113] No route to host
Retrying in 4.0 seconds
Connecting to 10.10.16.131:5000...
Connection error: [Errno 113] No route to host
Retrying in 5.0 seconds
^CStreaming stopped
pi5@pi06:~/banknote_stream $ python3 -c "from pathlib import Path; p=Path('stream.py'); p.write_text(p.read_text().replace('10.10.16.121','10.10.16.131'))"
pi5@pi06:~/banknote_stream $ grep -n 'aig-ip' stream.py
32:    parser.add_argument("--aig-ip", default="10.10.16.131")
pi5@pi06:~/banknote_stream $ cat stream.py
import argparse
import json
import socket
import struct
import time
from pathlib import Path

import cv2
import numpy as np


def load_photos(folder):
    photos = []

    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
            frame = cv2.imdecode(data, cv2.IMREAD_COLOR)

            if frame is not None:
                photos.append((frame, path.name))

    if not photos:
        raise ValueError("No evaluation photos found.")

    return photos


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--aig-ip", default="10.10.16.131")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--cam", choices=["cam1", "cam2"], default="cam1")
    parser.add_argument("--fps", type=int, default=15)

    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=0)
    source.add_argument("--photos", type=Path)

    parser.add_argument("--photo-seconds", type=float, default=3)

    args = parser.parse_args()

    if args.fps <= 0 or args.photo_seconds <= 0:
        parser.error("FPS and photo seconds must be positive")

    camera = None
    photos = None

    if args.photos is not None:
        photos = load_photos(args.photos)
    else:
        camera = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not camera.isOpened():
            camera.release()
            raise RuntimeError("Could not open camera")

    seq = 0
    backoff = 1.0
    period = 1.0 / args.fps
    start = time.monotonic()

    try:
        while True:
            try:
                print(f"Connecting to {args.aig_ip}:{args.port}...")

                with socket.create_connection(
                    (args.aig_ip, args.port), timeout=5.0
                ) as sock:

                    sock.setsockopt(
                        socket.IPPROTO_TCP, socket.TCP_NODELAY, 1
                    )
                    sock.setsockopt(
                        socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1
                    )

                    print(f"{args.cam} connected")

                    while True:
                        tick = time.monotonic()
                        sample_id = None
                        sample_name = None

                        if photos is not None:
                            index = int(
                                (tick - start) / args.photo_seconds
                            ) % len(photos)

                            frame, sample_name = photos[index]
                            sample_id = index + 1
                        else:
                            ok, frame = camera.read()

                            if not ok:
                                time.sleep(0.05)
                                continue

                        ts = time.time()

                        if frame.shape[:2] != (480, 640):
                            frame = cv2.resize(frame, (640, 480))

                        ok, encoded = cv2.imencode(
                            ".jpg",
                            frame,
                            [cv2.IMWRITE_JPEG_QUALITY, 85]
                        )

                        if not ok:
                            continue

                        jpeg = encoded.tobytes()

                        header = {
                            "cam": args.cam,
                            "seq": seq,
                            "ts": round(ts, 3),
                            "w": frame.shape[1],
                            "h": frame.shape[0],
                            "jpeg_len": len(jpeg)
                        }

                        if sample_name is not None:
                            header["sample_id"] = sample_id
                            header["sample_name"] = sample_name

                        hdr = json.dumps(header).encode("utf-8")

                        if len(hdr) > 4096 or len(jpeg) > 2097152:
                            continue

                        packet = (
                            struct.pack("!4sI", b"MNDT", len(hdr))
                            + hdr
                            + jpeg
                        )

                        sock.sendall(packet)
                        seq += 1
                        backoff = 1.0

                        if seq % args.fps == 0:
                            print(f"{args.cam}: {seq} frames sent")

                        time.sleep(
                            max(0, period - (time.monotonic() - tick))
                        )

            except OSError as e:
                print(f"Connection error: {e}")
                print(f"Retrying in {backoff} seconds")

                time.sleep(backoff)
                backoff = min(backoff * 2, 5.0)

    except KeyboardInterrupt:
        print("Streaming stopped")

    finally:
        if camera is not None:
            camera.release()


if __name__ == "__main__":
    main()
