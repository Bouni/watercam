"""Publish readings to MQTT with Home Assistant discovery."""

import json
import logging
import threading
import time

import paho.mqtt.client as mqtt

from . import __version__

log = logging.getLogger(__name__)


class MqttBridge:
    def __init__(self, cfg, workers):
        self.cfg = cfg
        self.workers = workers
        self.base = cfg.get("base_topic", "watercam")
        self.prefix = cfg.get("discovery_prefix", "homeassistant")
        self.min_interval = float(cfg.get("publish_interval", 5))
        self.status_topic = f"{self.base}/status"
        self.connected = False
        self.last_publish = {}
        self.last_camera = {}
        self.lock = threading.Lock()

        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2,
                                  client_id=cfg.get("client_id", "watercam"))
        if cfg.get("username"):
            self.client.username_pw_set(cfg["username"], cfg.get("password"))
        self.client.will_set(self.status_topic, "offline", retain=True)
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message
        self.client.reconnect_delay_set(1, 60)

    def start(self):
        self.client.connect_async(self.cfg.get("host", "localhost"), int(self.cfg.get("port", 1883)), 30)
        self.client.loop_start()

    # ------------------------------------------------------------------ #
    def _on_connect(self, client, userdata, flags, reason_code, properties):
        if reason_code.is_failure:
            log.error("MQTT connect failed: %s", reason_code)
            return
        log.info("MQTT connected")
        self.connected = True
        client.subscribe(f"{self.prefix}/status")  # HA restarted -> resend discovery
        self._announce()

    def _on_disconnect(self, client, userdata, flags, reason_code, properties):
        if self.connected:
            log.warning("MQTT disconnected: %s", reason_code)
        self.connected = False

    def _on_message(self, client, userdata, msg):
        if msg.topic == f"{self.prefix}/status" and msg.payload == b"online":
            self._announce()

    def _announce(self):
        for w in self.workers:
            self._discovery(w)
        self.client.publish(self.status_topic, "online", retain=True)
        with self.lock:
            self.last_publish.clear()
        for w in self.workers:
            self.publish(w, force=True)

    def _discovery(self, worker):
        name = worker.meter.name
        state = f"{self.base}/{name}/state"
        device = {
            "identifiers": [f"watercam_{name}"],
            "name": worker.meter.title,
            "manufacturer": "watercam",
            "model": "ESP32-CAM meter reader",
            "sw_version": __version__,
            "configuration_url": self.cfg.get("ui_url") or None,
        }
        device = {k: v for k, v in device.items() if v}
        avail = [{"topic": self.status_topic}]
        entities = {
            ("sensor", "value"): {
                "name": "Water",
                "device_class": "water",
                "state_class": "total_increasing",
                "unit_of_measurement": "m³",
                "suggested_display_precision": 4,
                "value_template": "{{ value_json.value }}",
            },
            ("sensor", "flow"): {
                "name": "Flow",
                "device_class": "volume_flow_rate",
                "state_class": "measurement",
                "unit_of_measurement": "L/min",
                "suggested_display_precision": 1,
                "value_template": "{{ value_json.flow }}",
            },
            ("sensor", "today"): {
                "name": "Today",
                "device_class": "water",
                "state_class": "total_increasing",
                "unit_of_measurement": "L",
                "suggested_display_precision": 0,
                "value_template": "{{ value_json.today }}",
            },
            ("binary_sensor", "camera"): {
                "name": "Camera",
                "device_class": "connectivity",
                "entity_category": "diagnostic",
                "value_template": "{{ 'ON' if value_json.camera else 'OFF' }}",
            },
            ("sensor", "last_reading"): {
                "name": "Last reading",
                "device_class": "timestamp",
                "entity_category": "diagnostic",
                "value_template": "{{ value_json.last_reading }}",
            },
            ("sensor", "success_rate"): {
                "name": "Readable frames",
                "unit_of_measurement": "%",
                "state_class": "measurement",
                "entity_category": "diagnostic",
                "suggested_display_precision": 0,
                "value_template": "{{ value_json.success_rate }}",
            },
            ("binary_sensor", "drum_alarm"): {
                "name": "Drum mismatch",
                "device_class": "problem",
                "entity_category": "diagnostic",
                "value_template": "{{ 'ON' if value_json.drum_alarm else 'OFF' }}",
            },
        }
        for (component, key), conf in entities.items():
            uid = f"watercam_{name}_{key}"
            payload = {
                **conf,
                "unique_id": uid,
                "object_id": uid,
                "state_topic": state,
                "availability": avail,
                "device": device,
            }
            self.client.publish(f"{self.prefix}/{component}/{uid}/config", json.dumps(payload), retain=True)

    # ------------------------------------------------------------------ #
    def publish(self, worker, force=False):
        """Called after every frame; publishes at most every publish_interval
        seconds, and immediately when the camera goes on/offline."""
        if not self.connected:
            return
        snap = worker.snapshot()
        name = snap["name"]
        now = time.time()
        with self.lock:
            cam_changed = self.last_camera.get(name) != snap["camera_online"]
            if not (force or cam_changed or now - self.last_publish.get(name, 0) >= self.min_interval):
                return
            self.last_publish[name] = now
            self.last_camera[name] = snap["camera_online"]
        r = snap["reading"]
        if r is None:  # nothing read yet: entities stay "unknown"
            return
        else:
            payload = {
                "value": round(r["value"], 4),
                "flow": round(r["flow_lpm"], 2),
                "today": round(snap["today_l"], 1) if snap["today_l"] is not None else None,
                "camera": snap["camera_online"],
                "last_reading": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(r["time"])),
                "success_rate": round(snap["stats"]["success_rate"] or 0, 1),
                "drum_alarm": r["drum_alarm"],
            }
        self.client.publish(f"{self.base}/{name}/state", json.dumps(payload), retain=True)
