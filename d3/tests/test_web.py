"""대시보드 조회 시험.  실행: cd d3 && python3 -m unittest discover tests"""
import json
import sqlite3
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

from hub.db import EventDB
from web.__main__ import Handler, delete_events, find_snap, parse_conf_request, summary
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

    def test_filter(self):
        db = EventDB(self.path)
        self.addCleanup(db.conn.close)
        self.add(db, "a", "cam1", 1, refund_grade="full", face_value=50000)
        self.add(db, "b", "cam1", 2, refund_grade="half")
        self.add(db, "c", "cam2", 3, refund_grade="full")
        self.add(db, "d", "cam2", 4, refund_grade=None)
        self.add(db, "out", "cam1", 9, kind="leave", face_value=50000)

        def ids(**kwargs):
            data = summary(self.path, **kwargs)
            self.assertEqual(sum(t["count"] for t in data["totals"]), 4)   # 누적은 거르지 않는다
            self.assertEqual(set(data["latest"]), {"cam1", "cam2"})
            return [r["id"] for r in data["history"]], data["count"]

        self.assertEqual(ids(), (["d", "c", "b", "a"], 4))
        self.assertEqual(ids(limit=1), (["d"], 4))
        self.assertEqual(ids(cam="cam1"), (["b", "a"], 2))
        self.assertEqual(ids(value="50000"), (["a"], 1))
        self.assertEqual(ids(cam="cam2", grade="full"), (["c"], 1))
        self.assertEqual(ids(grade="error"), (["d"], 1))
        self.assertEqual(ids(cam="' OR 1=1 --"), ([], 0))

    def test_missing_db_is_not_created(self):
        with self.assertRaises(sqlite3.Error):
            summary(self.path)
        self.assertFalse(self.path.exists())

    def test_delete(self):
        db = EventDB(self.path)
        self.addCleanup(db.conn.close)
        snap = self.path.parent / "snap"
        snap.mkdir()
        for event_id in ("c-1", "c-12", "c-2"):
            self.add(db, event_id, "cam1", 1, refund_grade="full")
        self.add(db, "c-3", "cam1", 1)   # 판정 중
        self.add(db, "out-1", "cam1", 2, kind="leave", enter_id="c-1")
        self.add(db, "out-2", "cam1", 2, kind="leave", enter_id="c-2")
        for name in ("c-1.jpg", "c-1_50000_F_74pct.jpg", "c-1_x_50000_F_74pct.jpg", "c-12.jpg", "c-3.jpg"):
            (snap / name).write_bytes(b"x")
        ids = ["c-1", "c-3", "out-2", "none", "*", "' OR 1=1 --"]
        self.assertEqual(delete_events(self.path, ids), (["c-1"], 0))
        left = {r[0] for r in db.conn.execute("SELECT id FROM events")}
        self.assertEqual(left, {"c-12", "c-2", "c-3", "out-2"})
        self.assertEqual({p.name for p in snap.iterdir()}, {"c-1_x_50000_F_74pct.jpg", "c-12.jpg", "c-3.jpg"})

    def test_delete_photo_named_by_full_id(self):
        """AI-G가 id에 권종과 신뢰도까지 붙여 보내면 사진 이름은 {id}.jpg다."""
        db = EventDB(self.path)
        self.addCleanup(db.conn.close)
        snap = self.path.parent / "snap"
        snap.mkdir()
        ids = ["cam2-1-0012_50000_F_74pct", "cam2-1-0013_5000_B_90pct"]
        for event_id in ids:
            self.add(db, event_id, "cam2", 1, refund_grade="full")
            (snap / f"{event_id}.jpg").write_bytes(b"x")
        self.assertEqual(delete_events(self.path, ids[:1]), (ids[:1], 0))
        self.assertEqual([p.name for p in snap.iterdir()], [f"{ids[1]}.jpg"])

    def test_delete_missing_db(self):
        with self.assertRaises(sqlite3.Error):
            delete_events(self.path, ["a"])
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

    def test_publish_cmd(self):
        self.assertFalse(self.live.publish_cmd({"set": {"conf": 0.7}}))
        sent = []

        class FakeClient:
            def publish(self, topic, payload=None, qos=0, retain=False):
                sent.append((topic, payload, qos, retain))
                return SimpleNamespace(rc=0, wait_for_publish=lambda timeout=None: None)

        self.live.connected = True
        self.live.client = FakeClient()
        ok = self.live.publish_cmd({"schema_version": "1.0", "target": "all", "set": {"conf": 0.7}})
        self.assertTrue(ok)
        self.assertEqual(len(sent), 1)
        topic, payload, qos, retain = sent[0]
        self.assertEqual(topic, "team01/aig/cmd")
        self.assertEqual(qos, 1)
        self.assertFalse(retain)
        self.assertEqual(json.loads(payload), {"schema_version": "1.0", "target": "all", "set": {"conf": 0.7}})

        self.live.client = SimpleNamespace(publish=lambda *a, **kw: SimpleNamespace(rc=1))
        with self.assertLogs("web", "WARNING"):
            self.assertFalse(self.live.publish_cmd({"set": {"conf": 0.7}}))

        # paho-mqtt 1.5.x 호환: wait_for_publish()가 timeout 인자를 받지 않는 경우
        def wait_no_timeout():
            return None

        self.live.client = SimpleNamespace(
            publish=lambda *a, **kw: SimpleNamespace(rc=0, wait_for_publish=wait_no_timeout, is_published=lambda: True)
        )
        self.assertTrue(self.live.publish_cmd({"set": {"conf": 0.75}}))


class ConfRequestTest(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(parse_conf_request({"conf": 0.6}), ("all", 0.6))
        self.assertEqual(parse_conf_request({"target": "cam1", "conf": 0.624}), ("cam1", 0.62))
        self.assertEqual(parse_conf_request({"target": "all", "conf": 0.01}), ("all", 0.01))
        self.assertEqual(parse_conf_request({"target": "cam_2", "conf": 0.99}), ("cam_2", 0.99))

    def test_invalid(self):
        for bad in (
            [],
            {},
            {"conf": 0},
            {"conf": 0.005},
            {"conf": 1.0},
            {"conf": float("nan")},
            {"conf": float("inf")},
            {"conf": True},
            {"conf": "0.6"},
            {"target": "", "conf": 0.6},
            {"target": "../a", "conf": 0.6},
            {"target": 1, "conf": 0.6},
        ):
            with self.assertRaises(ValueError):
                parse_conf_request(bad)


class ConfApiTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db_path = Path(tmp.name) / "t.db"
        self.live = Live("team01")
        self.sent = []

        class FakeClient:
            def __init__(self, sent):
                self.sent = sent

            def publish(self, topic, payload=None, qos=0, retain=False):
                self.sent.append((topic, payload, qos, retain))
                return SimpleNamespace(rc=0, wait_for_publish=lambda timeout=None: None)

        self.live.client = FakeClient(self.sent)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, db_path=db_path, live=self.live))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self._stop_server)

    def _stop_server(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def post_conf(self, body):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.server.server_port}/api/conf",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=2) as res:
                return res.status, json.loads(res.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode("utf-8"))

    def test_conf_endpoint(self):
        self.live.connected = True
        self.live.status["aig"] = {"online": True}
        status, body = self.post_conf({"target": "cam1", "conf": 0.72})
        self.assertEqual(status, 200)
        self.assertEqual(body, {"target": "cam1", "conf": 0.72})
        self.assertEqual(len(self.sent), 1)
        self.assertEqual(self.sent[0][0], "team01/aig/cmd")
        self.assertEqual(
            json.loads(self.sent[0][1]),
            {"schema_version": "1.0", "target": "cam1", "set": {"conf": 0.72}},
        )

        for bad in ({"target": "cam1", "conf": 1.5}, {"target": "cam1", "conf": "abc"}):
            code, _ = self.post_conf(bad)
            self.assertEqual(code, 400)

        self.live.connected = False
        code, _ = self.post_conf({"target": "all", "conf": 0.55})
        self.assertEqual(code, 503)

        self.live.connected = True
        self.live.status["aig"] = {"online": False}
        code, _ = self.post_conf({"target": "all", "conf": 0.55})
        self.assertEqual(code, 503)


if __name__ == "__main__":
    unittest.main()
