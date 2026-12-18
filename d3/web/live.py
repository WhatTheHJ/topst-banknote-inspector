"""MQTT로 오는 카메라 화면과 장치 상태의 최신값만 메모리에 둔다."""
import json
import logging
import os
import threading
import time

log = logging.getLogger("web")


class Live:
    def __init__(self, team):
        self.team = team
        self.connected = False
        self.client = None
        self.frames = {}   # cam -> (번호, JPEG)
        self.status = {}   # "aig" 또는 cam -> 마지막 상태
        self.changed = threading.Condition()

    def on_connect(self, client, *_):
        log.info("브로커 접속, 토픽 %s/#", self.team)
        self.connected = True
        client.subscribe([(f"{self.team}/+/frame", 0), (f"{self.team}/+/status", 1)])

    def on_disconnect(self, *_):
        log.warning("브로커 끊김")
        self.connected = False

    def on_message(self, _client, _userdata, m):
        _, name, kind = m.topic.rsplit("/", 2)
        if kind == "frame":
            with self.changed:
                self.frames[name] = (self.frames.get(name, (0,))[0] + 1, bytes(m.payload))
                self.changed.notify_all()
            return
        try:
            msg = json.loads(m.payload)
        except ValueError:
            msg = None
        if isinstance(msg, dict):
            self.status[name] = msg
        else:
            log.warning("상태 형식 오류 %s: %r", m.topic, m.payload[:200])

    def wait_frame(self, cam, after, timeout):
        """after번이 아닌 화면을 (번호, JPEG)로 돌려준다. 시간 안에 없으면 None."""
        with self.changed:
            ok = self.changed.wait_for(lambda: cam in self.frames and self.frames[cam][0] != after, timeout)
            return self.frames[cam] if ok else None

    def summary(self):
        # 브로커가 끊기면 마지막 상태를 믿을 수 없으므로 비운다
        return {"connected": self.connected, "status": dict(self.status) if self.connected else {}}

    def publish_cmd(self, payload):
        """AI-G 명령 토픽({team}/aig/cmd)으로 설정·제어 JSON을 보낸다."""
        if not self.connected or self.client is None:
            return False
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        info = self.client.publish(f"{self.team}/aig/cmd", payload=body, qos=1, retain=False)
        if getattr(info, "rc", 0) != 0:
            log.warning("명령 전송 실패 rc=%s", getattr(info, "rc", None))
            return False
        if hasattr(info, "wait_for_publish"):
            try:
                info.wait_for_publish(timeout=2.0)
            except TypeError:
                # paho-mqtt 1.5.x(Ubuntu apt 기본 패키지)는 wait_for_publish(timeout=...)을 지원하지 않는다
                deadline = time.monotonic() + 2.0
                while hasattr(info, "is_published") and not info.is_published() and time.monotonic() < deadline:
                    time.sleep(0.02)
                if hasattr(info, "is_published") and not info.is_published():
                    log.warning("명령 전송 확인 시간 초과")
                    return False
            except (RuntimeError, ValueError) as e:
                log.warning("명령 전송 확인 실패: %s", e)
                return False
        return True

    def start(self, broker):
        import paho.mqtt.client as mqtt

        args = (mqtt.CallbackAPIVersion.VERSION2,) if hasattr(mqtt, "CallbackAPIVersion") else ()  # paho 1.x/2.x
        # 대시보드를 여러 대 켜도 서로 끊지 않도록 ID에 프로세스 번호를 붙인다
        client = mqtt.Client(*args, client_id=f"{self.team}-web-{os.getpid()}")
        self.client = client
        client.on_connect = self.on_connect
        client.on_disconnect = self.on_disconnect
        client.on_message = self.on_message
        client.connect_async(broker, 1883, keepalive=10)
        client.loop_start()
