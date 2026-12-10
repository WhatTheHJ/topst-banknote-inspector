"""판정 기록 저장 (SQLite)."""
import sqlite3
from pathlib import Path

SCHEMA = Path(__file__).resolve().parent.parent / "schema.sql"
COLUMNS = ("note_id", "ts", "recv_ts", "denom", "area_ratio", "verdict", "amount",
           "conf", "infer_ms", "source", "model_ver", "damage_type")


class JudgmentDB:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path))
        self.conn.executescript(SCHEMA.read_text(encoding="utf-8"))

    def insert(self, msg, recv_ts):
        """한 건 저장. 이미 있는 note_id면 False (중복)."""
        row = {**msg, "recv_ts": recv_ts}
        cur = self.conn.execute(
            f"INSERT OR IGNORE INTO judgments ({','.join(COLUMNS)}) VALUES ({','.join('?' * len(COLUMNS))})",
            [row.get(c) for c in COLUMNS],
        )
        self.conn.commit()
        return cur.rowcount == 1
