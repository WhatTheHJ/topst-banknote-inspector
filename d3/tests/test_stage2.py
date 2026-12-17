"""2단계 추론 시험 (모델 파일 없이).  실행: cd d3 && python3 -m unittest discover tests"""
import tempfile
import unittest
from pathlib import Path

try:
    import cv2
    import numpy as np
    from hub.stage2 import MEAN, STD, Stage2Worker, preprocess, refund
except ImportError as e:
    raise unittest.SkipTest(f"추론 라이브러리 없음: {e}")

from hub.db import EventDB


class PreprocessTest(unittest.TestCase):
    def test_letterbox(self):
        bgr = np.zeros((480, 640, 3), np.uint8)
        bgr[:] = (10, 20, 200)
        out = preprocess(bgr, [0.25, 0.25, 0.75, 0.5])
        self.assertEqual((out.shape, out.dtype), ((1, 3, 256, 256), np.float32))
        pixels = np.rint((out[0].transpose(1, 2, 0) * STD + MEAN) * 255)
        self.assertEqual(pixels[128, 128].tolist(), [200, 20, 10])   # RGB 순서
        self.assertEqual(pixels[0, 128].tolist(), [114, 114, 114])   # 위아래 여백

    def test_box_at_edge(self):
        for box in ([0, 0, 1, 1], [0.999, 0.999, 1, 1], [0, 0, 0.001, 1]):
            self.assertEqual(preprocess(np.zeros((480, 640, 3), np.uint8), box).shape, (1, 3, 256, 256))

    def test_refund(self):
        got = [refund(5000, r) for r in (1.0, 0.75, 0.7499, 0.40, 0.3999, 0.0)]
        self.assertEqual(got, [("full", 5000), ("full", 5000), ("half", 2500), ("half", 2500), ("void", 0), ("void", 0)])


class WorkerTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.snap = Path(tmp.name)
        self.db = EventDB(self.snap / "t.db")
        self.addCleanup(self.db.conn.close)
        self.sent = []

    def add(self, event_id, recv_ts, photo=True):
        self.db.insert({"id": event_id, "cam": "cam1", "kind": "enter", "ts": 1, "recv_ts": recv_ts, "cls_id": 4,
                        "label": "10000_F", "infer_ms": 1, "conf": 0.9, "box": "[0.2, 0.2, 0.8, 0.8]", "count": 1,
                        "face_value": 10000, "refund_grade": "wait"})
        jpeg = cv2.imencode(".jpg", np.zeros((480, 640, 3), np.uint8))[1].tobytes()
        (self.snap / f"{event_id}.jpg").write_bytes(jpeg if photo else b"\xff\xd8\xff\xd9")

    def drain(self, model):
        Stage2Worker(self.snap / "t.db", self.snap, model, self.sent.append).drain(self.db)

    def grades(self):
        return dict(self.db.conn.execute("SELECT id, refund_grade FROM events"))

    def test_result_saved_and_published(self):
        self.add("b", 2)
        self.add("a", 1)
        self.drain(lambda _: 0.5)
        self.assertEqual([m["id"] for m in self.sent], ["a", "b"])   # 먼저 온 지폐부터
        self.assertEqual((self.sent[0]["refund_grade"], self.sent[0]["refund_amount"]), ("half", 5000))
        row = self.db.conn.execute("SELECT remaining_ratio, refund_grade, refund_amount FROM events WHERE id='a'")
        self.assertEqual(row.fetchone(), (0.5, "half", 5000))
        self.assertIsNone(self.db.next_wait())

    def test_bad_photo_does_not_stop_next(self):
        self.add("bad", 1, photo=False)
        self.add("good", 2)
        with self.assertLogs("hub", "WARNING"):
            self.drain(lambda _: 0.9)
        self.assertEqual(self.grades(), {"bad": "error", "good": "full"})
        self.assertIsNone(self.sent[0]["remaining_ratio"])

    def test_missing_photo(self):
        self.add("gone", 1)
        (self.snap / "gone.jpg").unlink()
        with self.assertLogs("hub", "WARNING"):
            self.drain(lambda _: 0.9)
        self.assertEqual(self.grades(), {"gone": "error"})


if __name__ == "__main__":
    unittest.main()
