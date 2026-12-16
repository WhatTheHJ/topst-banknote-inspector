"""지폐 진입·이탈 사건 저장 (SQLite)."""
import sqlite3
from pathlib import Path

SCHEMA = Path(__file__).resolve().parent.parent / "schema.sql"
COLUMNS = ("id", "cam", "kind", "ts", "recv_ts", "cls_id", "label", "infer_ms",
           "conf", "box", "count", "face_value", "source", "model_ver",
           "refund_grade", "dwell", "enter_id")


class EventDB:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path))
        self.conn.executescript(SCHEMA.read_text(encoding="utf-8"))

    def insert(self, row):
        """한 건 저장. 이미 있는 id면 False (중복). 값이 잘못되면 sqlite3.IntegrityError."""
        # INSERT OR IGNORE는 NOT NULL·CHECK 위반까지 조용히 버리므로 쓰지 않는다
        with self.conn:
            cur = self.conn.execute(
                f"INSERT INTO events ({','.join(COLUMNS)}) VALUES ({','.join('?' * len(COLUMNS))}) "
                "ON CONFLICT(id) DO NOTHING",
                [row.get(c) for c in COLUMNS],
            )
        return cur.rowcount == 1

    def exists(self, event_id):
        return self.conn.execute("SELECT 1 FROM events WHERE id = ?", (event_id,)).fetchone() is not None

    def find_enter(self, cam, cls_id, ts):
        """leave와 짝이 되는 가장 최근 enter의 id. 없으면 None."""
        found = self.conn.execute(
            "SELECT id FROM events WHERE kind = 'enter' AND cam = ? AND cls_id = ? AND ts <= ? "
            "AND id NOT IN (SELECT enter_id FROM events WHERE enter_id IS NOT NULL) "
            "ORDER BY ts DESC LIMIT 1",
            (cam, cls_id, ts),
        ).fetchone()
        return found[0] if found else None

    def next_wait(self):
        """2단계 추론을 기다리는 가장 오래된 enter. 없으면 None."""
        cur = self.conn.execute(
            "SELECT id, cam, label, box, face_value FROM events "
            "WHERE kind = 'enter' AND refund_grade = 'wait' ORDER BY recv_ts LIMIT 1")
        row = cur.fetchone()
        return dict(zip([c[0] for c in cur.description], row)) if row else None

    def set_result(self, event_id, result):
        with self.conn:
            self.conn.execute(
                "UPDATE events SET remaining_ratio = :remaining_ratio, refund_grade = :refund_grade, "
                "refund_amount = :refund_amount, stage2_ms = :stage2_ms WHERE id = :id",
                {**result, "id": event_id})
