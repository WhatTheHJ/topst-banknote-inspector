"""허브 저장 시험 (브로커 없이).  실행: cd d3 && python3 -m unittest discover tests"""
import base64
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from hub.__main__ import TEAM, Hub
from hub.db import EventDB

JPEG = b"\xff\xd8test\xff\xd9"


def enter(**kw):
    return {"schema_version": "1.0", "id": "cam1-100-0001", "cam": "cam1", "kind": "enter", "cls_id": 4,
            "label": "10000_F", "conf": 0.942, "box": [0.2, 0.3, 0.7, 0.6], "count": 1, "ts": 100.5,
            "infer_ms": 11.2, "image": base64.b64encode(JPEG).decode(), **kw}


def leave(**kw):
    return {"schema_version": "1.0", "id": "cam1-105-0002", "cam": "cam1", "kind": "leave", "cls_id": 4,
            "label": "10000_F", "dwell": 4.8, "ts": 105.3, "infer_ms": 10.9, **kw}


class HubTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.snap = Path(tmp.name) / "snap"
        self.db = EventDB(Path(tmp.name) / "t.db")
        self.addCleanup(self.db.conn.close)
        self.db.conn.row_factory = sqlite3.Row
        self.hub = Hub(self.db, self.snap)

    def send(self, msg, topic="cam1/event"):
        payload = msg if isinstance(msg, bytes) else json.dumps(msg).encode()
        self.hub.on_message(None, None, SimpleNamespace(topic=f"{TEAM}/{topic}", payload=payload))

    def rows(self):
        return self.db.conn.execute("SELECT * FROM events ORDER BY ts").fetchall()

    def test_enter(self):
        self.send({"online": True, "model": "v8n_512"}, "aig/status")
        self.send(enter(source="a.jpg"))
        row = self.rows()[0]
        self.assertEqual((row["refund_grade"], row["face_value"], row["source"], row["model_ver"]),
                         ("wait", 10000, "a.jpg", "v8n_512"))
        self.assertEqual(json.loads(row["box"]), [0.2, 0.3, 0.7, 0.6])
        self.assertEqual((self.snap / "cam1-100-0001.jpg").read_bytes(), JPEG)

    def test_status_logged_on_change_only(self):
        with self.assertLogs("hub", "INFO") as logs:
            for online in (True, True, False, False, True):
                self.send({"online": online}, "aig/status")
        self.assertEqual([r.getMessage() for r in logs.records],
                         ["AI-G 온라인", "AI-G 오프라인", "AI-G 온라인"])

    def test_duplicate(self):
        self.send(enter())
        self.send(enter())
        self.assertEqual(len(self.rows()), 1)

    def test_leave_pairs_once(self):
        self.send(enter())
        self.send(enter(id="cam2-100-0001", cam="cam2"), "cam2/event")
        self.send(leave())
        self.send(leave(id="cam1-106-0003", ts=106.0))
        ids = {r["id"]: r["enter_id"] for r in self.rows()}
        self.assertEqual(ids["cam1-105-0002"], "cam1-100-0001")
        self.assertIsNone(ids["cam1-106-0003"])

    def test_bad_messages_rejected(self):
        bad = [b"{", [], enter(conf=None), enter(id="../x"), enter(cam="cam2"), enter(cls_id=3),
               enter(box=[0.7, 0.3, 0.2, 0.6]), enter(image="%%"), enter(image="aGk="), enter(ts="x"),
               leave(kind="stay"), leave(dwell=None)]
        for msg in bad:
            with self.subTest(msg=msg), self.assertLogs("hub", "WARNING"):
                self.send(msg)
        self.assertEqual(self.rows(), [])
        self.assertEqual(list(self.snap.iterdir()), [])

    def test_db_does_not_hide_null(self):
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.insert({"id": "x"})


if __name__ == "__main__":
    unittest.main()
