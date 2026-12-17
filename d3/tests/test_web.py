"""대시보드 조회 시험.  실행: cd d3 && python3 -m unittest discover tests"""
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from hub.db import EventDB
from web.__main__ import find_snap, summary
from web.live import Live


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


class SnapTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name) / "snap"
        self.dir.mkdir()

    def find(self, event_id):
        path = find_snap(self.dir, event_id)
        return path and path.name

    def test_names(self):
        for name in ("cam1-1-0001.jpg", "cam2-1-0012_50000_F_74pct.jpg", "cam2-1-00123_1000_B_90pct.jpg"):
            (self.dir / name).write_bytes(b"x")
        self.assertEqual(self.find("cam1-1-0001"), "cam1-1-0001.jpg")
        self.assertEqual(self.find("cam2-1-0012"), "cam2-1-0012_50000_F_74pct.jpg")
        self.assertIsNone(self.find("cam2-1-001"))

    def test_bad_id(self):
        (self.dir.parent / "secret.jpg").write_bytes(b"x")
        (self.dir / "a_1.jpg").write_bytes(b"x")
        for event_id in ("", "*", "?", "../secret", "..%2Fsecret", "[a]"):
            self.assertIsNone(self.find(event_id))


class LiveTest(unittest.TestCase):
    def setUp(self):
        self.live = Live("team01")

    def send(self, topic, payload):
        self.live.on_message(None, None, SimpleNamespace(topic=f"team01/{topic}", payload=payload))

    def test_frame(self):
        self.assertIsNone(self.live.wait_frame("cam1", None, 0))
        self.send("cam1/frame", b"one")
        self.assertEqual(self.live.wait_frame("cam1", None, 0), (1, b"one"))
        self.assertIsNone(self.live.wait_frame("cam1", 1, 0))
        self.assertIsNone(self.live.wait_frame("cam2", None, 0))
        self.send("cam1/frame", b"two")
        self.assertEqual(self.live.wait_frame("cam1", 1, 0), (2, b"two"))

    def test_status(self):
        self.live.connected = True
        self.send("aig/status", b'{"online": true}')
        with self.assertLogs("web", "WARNING"):
            self.send("cam1/status", b"{")
        self.assertEqual(self.live.summary()["status"], {"aig": {"online": True}})
        self.live.on_disconnect()
        self.assertEqual(self.live.summary(), {"connected": False, "status": {}})


if __name__ == "__main__":
    unittest.main()
