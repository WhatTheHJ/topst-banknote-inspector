"""[1] MD5 해시 기반 중복 제거 (파일 바이트가 완전히 같은 이미지)."""
from __future__ import annotations

import hashlib


def md5_hex(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


class Deduplicator:
    def __init__(self) -> None:
        self._seen: dict[str, str] = {}

    def check(self, data: bytes, name: str) -> tuple[str, str | None]:
        """(md5, 먼저 본 파일명 또는 None)을 반환. None이면 새 이미지."""
        h = md5_hex(data)
        first = self._seen.get(h)
        if first is None:
            self._seen[h] = name
        return h, first
