"""대시보드 조회 시험.  실행: cd d3 && python3 -m unittest discover tests"""
import sqlite3
import tempfile
import unittest
from pathlib import Path

from hub.db import EventDB
from web.__main__ import summary


class SummaryTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "t.db"

    def add(self, db, event_id, cam, ts, kind="enter", **result):
        row = {"id": event_id, "cam": cam, "kind": kind, "ts": ts, "recv_ts": ts, "cls_id": 4,
               "label": "10000_F", "infer_ms": 11}
        if kind == "enter":
            row.update(conf=0.9, face_value=10000, refund_grade="wait")
        db.insert(row)
        for column, value in result.items():
            db.conn.execute(f"UPDATE events SET {column} = ? WHERE id = ?", (value, event_id))
        db.conn.commit()

    def test_summary(self):
        db = EventDB(self.path)
        self.addCleanup(db.conn.close)
        self.add(db, "b", "cam2", 1)
        for i in range(25):
            self.add(db, f"a{i}", "cam1", 10 + i, refund_grade="half", refund_amount=5000, remaining_ratio=0.6)
        self.add(db, "out", "cam1", 99, kind="leave")
        data = summary(self.path)
        self.assertEqual(len(data["history"]), 20)
        self.assertEqual(data["history"][0]["id"], "a24")
        self.assertEqual(data["latest"]["cam2"]["id"], "b")
        totals = {(t["cam"], t["grade"]): (t["count"], t["amount"]) for t in data["totals"]}
        self.assertEqual(totals, {("cam1", "half"): (25, 125000), ("cam2", "wait"): (1, 0)})

    def test_missing_db_is_not_created(self):
        with self.assertRaises(sqlite3.Error):
            summary(self.path)
        self.assertFalse(self.path.exists())


if __name__ == "__main__":
    unittest.main()
