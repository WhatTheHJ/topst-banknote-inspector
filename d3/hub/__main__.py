"""D3-G 허브: AI-G 결과를 MQTT로 받아 DB에 저장한다.  실행: cd d3 && python3 -m hub"""
import json
import logging
import os
import time

import paho.mqtt.client as mqtt

from .db import JudgmentDB

BROKER = os.environ.get("SMTM_BROKER", "127.0.0.1")
DB_PATH = os.path.expanduser(os.environ.get("SMTM_DB", "~/smtm/data/smtm.db"))
TOPIC_RESULT = "smtm/aig/result"   # IF-03
TOPIC_STATUS = "smtm/aig/status"   # IF-05
REQUIRED = ("note_id", "ts", "area_ratio", "verdict", "amount", "conf", "infer_ms", "source", "model_ver")

log = logging.getLogger("hub")
db = JudgmentDB(DB_PATH)


def on_connect(client, *_):
    log.info("브로커 접속 %s", BROKER)
    client.subscribe([(TOPIC_RESULT, 1), (TOPIC_STATUS, 0)])


def on_message(_client, _userdata, m):
    try:
        msg = json.loads(m.payload)
    except ValueError:
        log.warning("JSON 아님: %r", m.payload[:200])
        return

    if m.topic == TOPIC_STATUS:
        if msg.get("online") is False:
            log.warning("AI-G 오프라인")
        return

    missing = [k for k in REQUIRED if k not in msg]
    if missing:
        log.warning("필수 항목 없음 %s: %s", missing, msg)
        return
    if db.insert(msg, time.time()):
        log.info("저장 %s %s %s원", msg["note_id"], msg["verdict"], msg["amount"])
    else:
        log.info("중복 무시 %s", msg["note_id"])


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = (mqtt.CallbackAPIVersion.VERSION2,) if hasattr(mqtt, "CallbackAPIVersion") else ()  # paho 1.x/2.x
    client = mqtt.Client(*args, client_id="smtm-d3-hub", clean_session=False)
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(BROKER, 1883)
    client.loop_forever(retry_first_connection=True)


if __name__ == "__main__":
    main()
