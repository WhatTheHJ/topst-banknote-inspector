"""TCP Binary Stream Server (Pi 5 -> AI-G, Port 5000) implementing ICD Section 3."""
from __future__ import annotations

import json
import logging
import socket
import struct
import threading
import time
from dataclasses import dataclass

LOGGER = logging.getLogger("aig.stream")

MAGIC = b"MNDT"
PREFIX_STRUCT = struct.Struct("!4sI")
MAX_HEADER_LEN = 4096
MAX_JPEG_LEN = 2 * 1024 * 1024  # 2 MB


@dataclass
class FrameSlot:
    """Latest received frame for a single camera (1-slot overwrite buffer)."""

    cam: str
    seq: int
    ts: float
    w: int
    h: int
    jpeg_bytes: bytes
    recv_ts: float


def _recv_exact(
    sock: socket.socket,
    nbytes: int,
    stop_event: threading.Event,
    allow_idle_timeout: bool = False,
    max_mid_packet_timeouts: int = 5,
) -> bytes | None:
    """Read exact `nbytes` from `sock`; returns None on EOF, stop, or protocol timeout."""
    chunks: list[bytes] = []
    remaining = nbytes
    timeouts = 0
    while remaining > 0:
        if stop_event.is_set():
            return None
        try:
            chunk = sock.recv(remaining)
        except socket.timeout:
            if stop_event.is_set():
                return None
            if allow_idle_timeout and remaining == nbytes:
                continue
            timeouts += 1
            if timeouts < max_mid_packet_timeouts:
                continue
            return None
        except OSError:
            return None
        if not chunk:
            return None
        timeouts = 0
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


class TcpStreamServer:
    """Multi-camera TCP binary stream receiver with 1-slot latest-frame overwrite per camera."""

    def __init__(self, host: str = "0.0.0.0", port: int = 5000) -> None:
        self.host = host
        self.port = int(port)
        self._server_sock: socket.socket | None = None
        self._stop_event = threading.Event()
        self._accept_thread: threading.Thread | None = None
        self._client_threads: list[threading.Thread] = []
        self._client_socks: set[socket.socket] = set()

        self._cond = threading.Condition()
        self._slots: dict[str, FrameSlot | None] = {}
        self._last_recv_ts: dict[str, float] = {}
        self._rr_order: list[str] = []
        self._rr_idx = 0

    @property
    def bound_port(self) -> int:
        if self._server_sock is None:
            return self.port
        return int(self._server_sock.getsockname()[1])

    def start(self) -> None:
        if self._accept_thread is not None and self._accept_thread.is_alive():
            return
        self._stop_event.clear()
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.host, self.port))
        sock.listen(8)
        sock.settimeout(0.5)
        self._server_sock = sock

        self._accept_thread = threading.Thread(target=self._accept_loop, name="tcp-accept", daemon=True)
        self._accept_thread.start()
        LOGGER.info("TCP binary stream server listening on %s:%d", self.host, self.bound_port)

    def stop(self) -> None:
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()
        if self._server_sock is not None:
            try:
                self._server_sock.close()
            except OSError:
                pass
            self._server_sock = None
        for csock in list(self._client_socks):
            try:
                csock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                csock.close()
            except OSError:
                pass
        if self._accept_thread is not None:
            self._accept_thread.join(timeout=2.0)
        for t in list(self._client_threads):
            t.join(timeout=1.0)

    def _accept_loop(self) -> None:
        assert self._server_sock is not None
        while not self._stop_event.is_set():
            try:
                conn, addr = self._server_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break

            t = threading.Thread(
                target=self._handle_client,
                args=(conn, addr),
                name=f"tcp-client-{addr[0]}:{addr[1]}",
                daemon=True,
            )
            self._client_threads.append(t)
            t.start()

    def _handle_client(self, conn: socket.socket, addr: tuple[str, int]) -> None:
        self._client_socks.add(conn)
        try:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            conn.settimeout(1.0)
            LOGGER.info("Stream client connected: %s:%d", addr[0], addr[1])

            while not self._stop_event.is_set():
                prefix = _recv_exact(conn, PREFIX_STRUCT.size, self._stop_event, allow_idle_timeout=True)
                if prefix is None:
                    break
                magic, header_len = PREFIX_STRUCT.unpack(prefix)
                if magic != MAGIC or header_len == 0 or header_len > MAX_HEADER_LEN:
                    LOGGER.warning("Invalid packet prefix from %s:%d (magic=%r, header_len=%d)", addr[0], addr[1], magic, header_len)
                    break

                header_bytes = _recv_exact(conn, header_len, self._stop_event)
                if header_bytes is None:
                    break
                try:
                    hdr = json.loads(header_bytes.decode("utf-8"))
                    cam = str(hdr["cam"])
                    seq = int(hdr["seq"])
                    ts = float(hdr["ts"])
                    w = int(hdr["w"])
                    h = int(hdr["h"])
                    jpeg_len = int(hdr["jpeg_len"])
                except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                    LOGGER.warning("Invalid header JSON from %s:%d: %s", addr[0], addr[1], exc)
                    break

                if not cam or w <= 0 or h <= 0 or jpeg_len <= 0 or jpeg_len > MAX_JPEG_LEN:
                    LOGGER.warning("Invalid header values from %s:%d: %s", addr[0], addr[1], hdr)
                    break

                jpeg_bytes = _recv_exact(conn, jpeg_len, self._stop_event)
                if jpeg_bytes is None:
                    break

                now = time.time()
                slot = FrameSlot(cam=cam, seq=seq, ts=ts, w=w, h=h, jpeg_bytes=jpeg_bytes, recv_ts=now)
                with self._cond:
                    self._slots[cam] = slot
                    self._last_recv_ts[cam] = now
                    if cam not in self._rr_order:
                        self._rr_order.append(cam)
                    self._cond.notify_all()
        finally:
            self._client_socks.discard(conn)
            try:
                conn.close()
            except OSError:
                pass
            LOGGER.info("Stream client disconnected: %s:%d", addr[0], addr[1])

    def pop_latest_frame(self, timeout: float = 0.2) -> FrameSlot | None:
        """Pop the next available latest-frame slot in round-robin order across cameras."""
        deadline = time.monotonic() + timeout
        with self._cond:
            while not self._stop_event.is_set():
                n = len(self._rr_order)
                for offset in range(n):
                    idx = (self._rr_idx + offset) % n
                    cam = self._rr_order[idx]
                    slot = self._slots.get(cam)
                    if slot is not None:
                        self._slots[cam] = None
                        self._rr_idx = (idx + 1) % n
                        return slot
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cond.wait(timeout=remaining)
        return None

    def get_last_recv_ts(self, cam: str) -> float | None:
        with self._cond:
            return self._last_recv_ts.get(cam)

    def get_active_cameras(self, timeout_sec: float = 3.0, now: float | None = None) -> list[str]:
        ref = time.time() if now is None else now
        with self._cond:
            return [cam for cam, ts in self._last_recv_ts.items() if (ref - ts) < timeout_sec]
