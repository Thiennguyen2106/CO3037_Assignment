import json
import logging

import paho.mqtt.client as mqtt

import config


def to_telemetry(d):
    """Map TV3 fields to CoreIOT telemetry keys."""
    return {
        "temperature": d["temp"],
        "gas_level": d["gas"],
        "person_present": int(bool(d["ble_present"])),
        "audio_alert": d["audio_event"],
        "fan_relay": int(bool(d["fan_state"])),
        "buzzer_alarm": int(bool(d["buzzer_state"])),
    }


class CloudClient:
    def __init__(self, on_rpc=None):
        self.on_rpc = on_rpc
        self.last_state = {"fan": False, "buzzer": False}
        try:
            self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        except AttributeError:
            self.client = mqtt.Client()
        self.client.username_pw_set(config.ACCESS_TOKEN)
        self.client.reconnect_delay_set(1, 30)
        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message
        self.client.on_disconnect = lambda *a: logging.warning("MQTT disconnected, reconnecting...")

    def _on_connect(self, client, userdata, flags, rc, *args):
        logging.info("MQTT connect: %s", rc)
        client.subscribe("v1/devices/me/rpc/request/+")

    def _on_message(self, client, userdata, msg):
        try:
            req_id = msg.topic.split("/")[-1]
            body = json.loads(msg.payload.decode("utf-8"))
            method = body.get("method", "")
            params = body.get("params")
            logging.info("<- CoreIOT RPC: %s(%s)", method, params)

            resp = params
            if method == "setFan":
                state = bool(params)
                self.last_state["fan"] = state
                if self.on_rpc:
                    self.on_rpc(fan=state)
                resp = state
            elif method == "getFan":
                resp = self.last_state["fan"]
            elif method == "setBuzzer":
                state = bool(params)
                self.last_state["buzzer"] = state
                if self.on_rpc:
                    self.on_rpc(buzzer=state)
                resp = state
            elif method == "getBuzzer":
                resp = self.last_state["buzzer"]

            client.publish(f"v1/devices/me/rpc/response/{req_id}", json.dumps(resp), qos=1)
        except Exception as e:
            logging.warning("RPC error: %s", e)

    def connect(self):
        self.client.connect_async(config.MQTT_HOST, config.MQTT_PORT, keepalive=60)
        self.client.loop_start()

    def publish(self, data, extra=None):
        self.last_state["fan"] = bool(data["fan_state"])
        self.last_state["buzzer"] = bool(data["buzzer_state"])
        payload = to_telemetry(data)
        if extra:
            payload.update(extra)
        self.client.publish(config.TELEMETRY_TOPIC, json.dumps(payload), qos=1)
        logging.info("-> CoreIOT: %s", payload)

    def stop(self):
        self.client.loop_stop()
        self.client.disconnect()

