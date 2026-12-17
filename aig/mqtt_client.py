"""MQTT client wrapper for TOPST AI-G <-> D3-G communication (ICD Section 4)."""
from __future__ import annotations

import json
import logging
from typing import Any, Callable

from .config import SCHEMA_VERSION

LOGGER = logging.getLogger("aig.mqtt")


class BaseMqttPublisher:
    """Common publisher/subscriber interface used by AigServer."""

    def connect(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def publish_aig_status(self, payload: dict[str, Any]) -> None:
        pass

    def publish_cam_status(self, cam: str, payload: dict[str, Any]) -> None:
        pass

    def publish_frame(self, cam: str, jpeg_bytes: bytes) -> None:
        pass

    def publish_det(self, cam: str, payload: dict[str, Any]) -> None:
        pass

    def publish_event(self, cam: str, payload: dict[str, Any]) -> None:
        pass


class NullMqttClient(BaseMqttPublisher):
    """No-op MQTT publisher for dry-run / local debugging (`--no-mqtt`)."""

    def publish_event(self, cam: str, payload: dict[str, Any]) -> None:
        LOGGER.info(
            "[DRY-RUN event] cam=%s kind=%s label=%s id=%s",
            cam,
            payload.get("kind"),
            payload.get("label"),
            payload.get("id"),
        )


class AigMqttClient(BaseMqttPublisher):
    """Paho-MQTT client configured with ICD v1.0 QoS, Retain, LWT, and auto-reconnect."""

    def __init__(
        self,
        team: str,
        broker_host: str,
        broker_port: int = 1883,
        on_cmd: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        try:
            import paho.mqtt.client as mqtt  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "paho-mqtt is required for MQTT mode. Install with `pip install paho-mqtt` or pass `--no-mqtt`."
            ) from exc

        self.team = team
        self.broker_host = broker_host
        self.broker_port = int(broker_port)
        self.client_id = f"{team}-aig"
        self._on_cmd_cb = on_cmd

        if hasattr(mqtt, "CallbackAPIVersion"):
            self._client = mqtt.Client(
                callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
                client_id=self.client_id,
            )
        else:
            self._client = mqtt.Client(client_id=self.client_id)

        lwt_payload = json.dumps({"schema_version": SCHEMA_VERSION, "online": False}, separators=(",", ":"))
        self._client.will_set(f"{self.team}/aig/status", payload=lwt_payload, qos=1, retain=True)
        self._client.reconnect_delay_set(min_delay=1, max_delay=5)
        self._client.on_connect = self._handle_connect
        self._client.on_disconnect = self._handle_disconnect
        self._client.on_message = self._handle_message

    def _handle_connect(self, client: Any, userdata: Any, flags: Any, reason_code: Any, properties: Any = None) -> None:
        cmd_topic = f"{self.team}/aig/cmd"
        client.subscribe(cmd_topic, qos=1)
        LOGGER.info("Connected to MQTT broker %s:%d (rc=%s), subscribed to %s", self.broker_host, self.broker_port, reason_code, cmd_topic)

    def _handle_disconnect(self, client: Any, userdata: Any, *args: Any) -> None:
        LOGGER.warning("Disconnected from MQTT broker %s:%d; auto-reconnect active", self.broker_host, self.broker_port)

    def _handle_message(self, client: Any, userdata: Any, msg: Any) -> None:
        if self._on_cmd_cb is None:
            return
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            LOGGER.warning("Malformed cmd JSON on %s: %s", msg.topic, exc)
            return
        if isinstance(payload, dict):
            try:
                self._on_cmd_cb(payload)
            except Exception:
                LOGGER.exception("Unhandled error in cmd callback")

    def connect(self) -> None:
        self._client.connect_async(self.broker_host, self.broker_port, keepalive=10)
        self._client.loop_start()

    def stop(self) -> None:
        try:
            offline = json.dumps({"schema_version": SCHEMA_VERSION, "online": False}, separators=(",", ":"))
            info = self._client.publish(f"{self.team}/aig/status", payload=offline, qos=1, retain=True)
            info.wait_for_publish(timeout=1.0)
        except Exception:
            pass
        try:
            self._client.disconnect()
        except Exception:
            pass
        self._client.loop_stop()

    def _pub_json(self, topic: str, payload: dict[str, Any], qos: int, retain: bool) -> None:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        self._client.publish(topic, payload=body, qos=qos, retain=retain)

    def publish_aig_status(self, payload: dict[str, Any]) -> None:
        self._pub_json(f"{self.team}/aig/status", payload, qos=1, retain=True)

    def publish_cam_status(self, cam: str, payload: dict[str, Any]) -> None:
        self._pub_json(f"{self.team}/{cam}/status", payload, qos=1, retain=True)

    def publish_frame(self, cam: str, jpeg_bytes: bytes) -> None:
        self._client.publish(f"{self.team}/{cam}/frame", payload=jpeg_bytes, qos=0, retain=False)

    def publish_det(self, cam: str, payload: dict[str, Any]) -> None:
        self._pub_json(f"{self.team}/{cam}/det", payload, qos=0, retain=False)

    def publish_event(self, cam: str, payload: dict[str, Any]) -> None:
        self._pub_json(f"{self.team}/{cam}/event", payload, qos=1, retain=False)
