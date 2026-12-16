"""2단계 추론: 지폐 사진에서 잔존율을 구하고 환불등급을 정한다."""
import json
import logging
import sqlite3
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .db import EventDB

SIZE = 256
CROP_PAD = 0.08
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
RETRY_SEC = 5   # DB 오류 뒤 다시 시도할 때까지

log = logging.getLogger("hub")


def preprocess(bgr, box):
    """지폐를 잘라 모델 입력 (1, 3, 256, 256)으로 바꾼다.

    train/stage2_ratio/dataset.py의 crop_and_letterbox와 같아야 한다. 다르면 오류 없이 잔존율만 틀어진다.
    """
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = box[0] * w, box[1] * h, box[2] * w, box[3] * h
    pad_x, pad_y = max(x2 - x1, 2.0) * CROP_PAD, max(y2 - y1, 2.0) * CROP_PAD
    left = max(0, min(w - 2, int(round(x1 - pad_x))))
    top = max(0, min(h - 2, int(round(y1 - pad_y))))
    right = max(left + 2, min(w, int(round(x2 + pad_x))))
    bottom = max(top + 2, min(h, int(round(y2 + pad_y))))
    rgb = cv2.cvtColor(bgr[top:bottom, left:right], cv2.COLOR_BGR2RGB)

    ch, cw = rgb.shape[:2]
    scale = min(SIZE / cw, SIZE / ch)
    nw = max(1, min(SIZE, round(cw * scale)))
    nh = max(1, min(SIZE, round(ch * scale)))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    canvas = np.full((SIZE, SIZE, 3), 114, dtype=np.uint8)
    y, x = (SIZE - nh) // 2, (SIZE - nw) // 2
    canvas[y:y + nh, x:x + nw] = resized

    arr = (canvas.astype(np.float32) / 255.0 - MEAN) / STD
    return np.ascontiguousarray(arr.transpose(2, 0, 1)[None])


def refund(face_value, ratio):
    """한국은행 기준 (환불등급, 환불액)."""
    if ratio >= 0.75:
        return "full", face_value
    if ratio >= 0.40:
        return "half", face_value // 2
    return "void", 0


class RatioModel:
    """잔존율 ONNX 모델. 출력은 [잔존율, void, half, full] 순서이고 잔존율만 쓴다."""

    def __init__(self, path):
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        # 모델이 틀렸으면 지폐가 들어오기 전에 알 수 있게 한 번 돌려 본다
        self(np.zeros((1, 3, SIZE, SIZE), dtype=np.float32))

    def __call__(self, tensor):
        out = self.session.run(None, {self.input_name: tensor})[0]
        if out.shape != (1, 4):
            raise ValueError(f"모델 출력 모양이 (1, 4)가 아님: {out.shape}")
        ratio = float(out[0, 0])
        if not np.isfinite(ratio):
            raise ValueError(f"잔존율이 숫자가 아님: {ratio}")
        return min(1.0, max(0.0, ratio))


class Stage2Worker(threading.Thread):
    """DB에서 wait인 줄을 오래된 것부터 처리한다. 허브를 다시 켜면 남은 줄부터 이어진다."""

    def __init__(self, db_path, snap_dir, model, publish):
        super().__init__(name="stage2", daemon=True)
        self.db_path, self.snap_dir = db_path, Path(snap_dir)
        self.model, self.publish = model, publish
        self.wake = threading.Event()

    def run(self):
        db = EventDB(self.db_path)   # SQLite 연결은 스레드마다 따로 만든다
        while True:
            self.wake.clear()
            try:
                self.drain(db)
            except sqlite3.Error as e:
                log.warning("2단계 DB 오류, %d초 뒤 다시 시도: %s", RETRY_SEC, e)
                self.wake.wait(RETRY_SEC)
                continue
            self.wake.wait()

    def drain(self, db):
        while (event := db.next_wait()) is not None:
            result = self.judge(event)
            db.set_result(event["id"], result)
            self.publish({
                "schema_version": "1.0", "id": event["id"], "cam": event["cam"], "label": event["label"],
                "face_value": event["face_value"], **result, "ts": time.time(),
            })
            if result["refund_grade"] != "error":
                log.info("판정 %s %s 잔존율 %.1f%% %d원", event["id"], result["refund_grade"],
                         result["remaining_ratio"] * 100, result["refund_amount"])

    def judge(self, event):
        start = time.perf_counter()
        try:
            data = (self.snap_dir / f"{event['id']}.jpg").read_bytes()
            bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError("사진을 열 수 없음")
            ratio = self.model(preprocess(bgr, json.loads(event["box"])))
        except Exception as e:   # 한 장이 실패해도 다음 지폐는 계속 처리한다
            log.warning("판정 실패 %s: %s", event["id"], e)
            return {"remaining_ratio": None, "refund_grade": "error", "refund_amount": None, "stage2_ms": None}
        grade, amount = refund(event["face_value"], ratio)
        return {"remaining_ratio": ratio, "refund_grade": grade, "refund_amount": amount,
                "stage2_ms": round((time.perf_counter() - start) * 1000, 1)}
