"""D3-G 허브: AI-G 사건을 저장하고 2단계 추론으로 환불등급을 정한다.  실행: cd d3 && python3 -m hub"""
import json
import logging
import os
import sqlite3
import time
from pathlib import Path

import paho.mqtt.client as mqtt

from .db import EventDB
from .events import parse

TEAM = os.environ.get("SMTM_TEAM", "smtm")   # 토픽 접두어
BROKER = os.environ.get("SMTM_BROKER", "127.0.0.1")
DB_PATH = Path(os.environ.get("SMTM_DB", "~/smtm/data/smtm.db")).expanduser()
SNAP_DIR = DB_PATH.parent / "snap"
MODEL_PATH = Path(os.environ.get("SMTM_STAGE2_MODEL", "~/smtm/models/mobilenet_v2_256.onnx")).expanduser()
TOPIC_EVENT = f"{TEAM}/+/event"        # IF-03
TOPIC_RESULT = f"{TEAM}/gw/result"     # IF-04
TOPIC_STATUS = f"{TEAM}/aig/status"    # IF-05

log = logging.getLogger("hub")


class Hub:
    def __init__(self, db, snap_dir):
        self.db = db
        self.snap_dir = Path(snap_dir)
        self.snap_dir.mkdir(parents=True, exist_ok=True)
        self.stage1_model = None   # AI-G status가 알려 준 현재 모델
        self.aig_online = None     # 직전 AI-G 상태. 아직 모르면 None
        self.on_enter = lambda: None   # enter를 저장한 뒤 부른다

    def on_connect(self, client, *_):
        log.info("브로커 접속 %s", BROKER)
        client.subscribe([(TOPIC_EVENT, 1), (TOPIC_STATUS, 1)])

    def on_message(self, _client, _userdata, m):
        try:
            msg = json.loads(m.payload)
        except ValueError:
            log.warning("JSON 아님 %s: %r", m.topic, m.payload[:200])
            return
        try:
            if m.topic == TOPIC_STATUS:
                self.handle_status(msg)
            else:
                self.handle_event(msg, m.topic.split("/")[-2])
        except (ValueError, sqlite3.Error, OSError) as e:
            log.warning("처리 실패 %s: %s", m.topic, e)

    def handle_status(self, msg):
        if not isinstance(msg, dict):
            raise ValueError("JSON 객체가 아님")
        online = msg.get("online")
        # 5초마다 오는 메시지라 상태가 바뀔 때만 남긴다
        if isinstance(online, bool) and online != self.aig_online:
            self.aig_online = online
            if online:
                log.info("AI-G 온라인")
            else:
                log.warning("AI-G 오프라인")
        self.stage1_model = msg.get("model") or self.stage1_model

    def handle_event(self, msg, cam):
        row, image = parse(msg, cam)
        if self.db.exists(row["id"]):
            log.info("중복 무시 %s", row["id"])
            return
        row["recv_ts"] = time.time()
        if row["kind"] == "enter":
            row["model_ver"] = row["model_ver"] or self.stage1_model
            # 사진을 먼저 써서 wait 상태인 줄에는 항상 사진이 있게 한다
            (self.snap_dir / f"{row['id']}.jpg").write_bytes(image)
        else:
            row["enter_id"] = self.db.find_enter(row["cam"], row["cls_id"], row["ts"])
            if row["enter_id"] is None:
                log.warning("짝이 되는 enter 없음 %s", row["id"])
        self.db.insert(row)
        log.info("저장 %s %s %s", row["id"], row["kind"], row["label"])
        if row["kind"] == "enter":
            self.on_enter()


def start_stage2(client):
    """2단계 추론 시작. 준비가 안 됐으면 None이고, 저장은 추론 없이 계속한다."""
    if not MODEL_PATH.is_file():
        log.warning("2단계 모델 없음, 저장만 한다: %s", MODEL_PATH)
        return None
    try:
        from .stage2 import RatioModel, Stage2Worker
        model = RatioModel(MODEL_PATH)
    except Exception as e:   # 라이브러리 없음, 깨진 모델 등
        log.warning("2단계 준비 실패, 저장만 한다: %s", e)
        return None

    def publish(result):
        client.publish(TOPIC_RESULT, json.dumps(result, ensure_ascii=False), qos=1)

    worker = Stage2Worker(DB_PATH, SNAP_DIR, model, publish)
    worker.start()
    log.info("2단계 추론 시작 %s", MODEL_PATH)
    return worker


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    hub = Hub(EventDB(DB_PATH), SNAP_DIR)
    args = (mqtt.CallbackAPIVersion.VERSION2,) if hasattr(mqtt, "CallbackAPIVersion") else ()  # paho 1.x/2.x
    client = mqtt.Client(*args, client_id=f"{TEAM}-hub", clean_session=False)
    client.on_connect = hub.on_connect
    client.on_message = hub.on_message
    worker = start_stage2(client)
    if worker:
        hub.on_enter = worker.wake.set
    client.connect(BROKER, 1883, keepalive=10)
    client.loop_forever(retry_first_connection=True)


if __name__ == "__main__":
    main()
