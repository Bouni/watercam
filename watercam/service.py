"""One worker thread per meter: fetch, read, keep statistics and history."""

import csv
import json
import logging
import os
import threading
import time
from collections import Counter, deque
from datetime import datetime

import cv2

from .pictures import DailyPicture
from .reader import Meter, annotate, fetch_jpeg

log = logging.getLogger(__name__)

CAMERA_TIMEOUT = 15  # s without a successful fetch -> camera offline
HISTORY_SECONDS = 48 * 3600
LOG_EVERY = 60  # s between history samples / CSV rows


class MeterWorker(threading.Thread):
    def __init__(self, name, cfg, config_dir, data_dir, on_update=None, pictures_dir=None):
        super().__init__(name=f"meter-{name}", daemon=True)
        self.meter = Meter(name, cfg, config_dir, data_dir)
        self.interval = float(cfg.get("interval", 1.0))
        self.data_dir = data_dir
        self.pictures = DailyPicture(pictures_dir, name) if pictures_dir else None
        self.on_update = on_update or (lambda worker: None)
        self.lock = threading.Lock()
        self.started = time.time()
        # statistics
        self.frames = Counter()  # ok / rejected / unusable / fetch_error
        self.reasons = Counter()
        self.fetch_ms = deque(maxlen=60)
        self.frame_times = deque(maxlen=60)
        self.last_fetch_ok = 0.0
        self.last_error = None
        self.last_error_time = None
        self.result = None  # last good reading (dict without images)
        self.last_status = None  # status of the last frame
        self.raw_jpeg = None
        self.annotated_jpeg = None
        self.image_time = None
        # history: (t, value) once per LOG_EVERY
        self.csv_path = os.path.join(data_dir, f"{name}.csv")
        self.history = deque()
        self._load_history()
        self.day = self._load_day()

    # ------------------------------------------------------------------ #
    def _load_history(self):
        if not os.path.exists(self.csv_path):
            return
        cutoff = time.time() - HISTORY_SECONDS
        with open(self.csv_path) as fh:
            for row in csv.DictReader(fh):
                try:
                    t = datetime.fromisoformat(row["timestamp"]).timestamp()
                except (KeyError, ValueError):
                    continue
                if t >= cutoff:
                    self.history.append((t, float(row["value_m3"])))

    def _day_path(self):
        return os.path.join(self.data_dir, f"{self.meter.name}_day.json")

    def _load_day(self):
        try:
            with open(self._day_path()) as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return None

    def _roll_day(self, value, now):
        today = datetime.fromtimestamp(now).date().isoformat()
        if self.day is None or self.day.get("date") != today:
            self.day = {"date": today, "start": value}
            with open(self._day_path(), "w") as fh:
                json.dump(self.day, fh)

    def _log_sample(self, now, res):
        if self.history and now - self.history[-1][0] < LOG_EVERY:
            return
        self.history.append((now, res["value"]))
        while self.history and self.history[0][0] < now - HISTORY_SECONDS:
            self.history.popleft()
        new = not os.path.exists(self.csv_path)
        with open(self.csv_path, "a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["timestamp", "value_m3", "flow_l_min", "dials", "drum_check"])
            w.writerow([datetime.fromtimestamp(now).isoformat(timespec="seconds"),
                        f"{res['value']:.4f}", f"{res['flow_lpm']:.2f}",
                        " ".join(f"{v:.2f}" for v in res["dials"]),
                        _drum_str(res["drum_check"])])

    # ------------------------------------------------------------------ #
    def run(self):
        while True:
            t0 = time.time()
            try:
                self.step()
            except Exception as e:  # keep the worker alive whatever happens
                log.exception("%s: unexpected error", self.meter.name)
                self._error(f"internal error: {e}")
            time.sleep(max(0.0, self.interval - (time.time() - t0)))

    def _error(self, msg):
        with self.lock:
            self.last_error = msg
            self.last_error_time = time.time()

    def step(self):
        m = self.meter
        t_fetch = time.time()
        try:
            img, jpeg = fetch_jpeg(m.url)
        except Exception as e:
            with self.lock:
                self.frames["fetch_error"] += 1
            self._error(f"camera: {e}")
            self.on_update(self)
            return
        now = time.time()
        a = m.analyse(img)
        res = m.update(a, now)
        if self.pictures and m.state:
            self.pictures.offer(jpeg, res, m.state, now)
        ok, raw = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        ann = None
        if res is not None:
            # rejected readings too: annotate() shows the reason instead of the value
            ann_img = annotate(m, res)
            _, ann = cv2.imencode(".jpg", ann_img, [cv2.IMWRITE_JPEG_QUALITY, 85])

        with self.lock:
            self.last_fetch_ok = now
            self.fetch_ms.append((now - t_fetch) * 1000)
            self.frame_times.append(now)
            self.raw_jpeg = raw.tobytes() if ok else None
            self.annotated_jpeg = ann.tobytes() if ann is not None else self.raw_jpeg
            self.image_time = now
            if res is None:
                self.frames["unusable"] += 1
                self.reasons["alignment failed / needle not found"] += 1
                self.last_status = "unusable"
            elif not res["ok"]:
                self.frames["rejected"] += 1
                self.reasons[res["reason"].split(" (")[0].split(" -")[0].split(" +")[0]] += 1
                self.last_status = res["reason"]
            else:
                self.frames["ok"] += 1
                self.last_status = "ok"
                self._roll_day(res["value"], now)
                self.result = {
                    "value": res["value"],
                    "flow_lpm": res["flow_lpm"],
                    "dials": res["dials"],
                    "dropped": res["dropped"],
                    "score": res["disagreement"],
                    "drum_check": res["drum_check"],
                    "drum_alarm": res["drum_alarm"],
                    "time": now,
                }
                self._log_sample(now, res)
        self.on_update(self)

    # ------------------------------------------------------------------ #
    def camera_online(self, now=None):
        now = now or time.time()
        return now - self.last_fetch_ok < CAMERA_TIMEOUT

    def snapshot(self):
        """JSON-serialisable status for the web UI and MQTT."""
        now = time.time()
        with self.lock:
            total = sum(self.frames.values())
            r = dict(self.result) if self.result else None
            fps = 0.0
            if len(self.frame_times) > 1:
                span = self.frame_times[-1] - self.frame_times[0]
                fps = (len(self.frame_times) - 1) / span if span > 0 else 0.0
            today_l = None
            if r and self.day:
                today_l = (r["value"] - self.day["start"]) * 1000
            hour_l = None
            if r:
                past = [v for t, v in self.history if t >= now - 3600]
                if past:
                    hour_l = (r["value"] - past[0]) * 1000
            return {
                "name": self.meter.name,
                "title": self.meter.title,
                "now": now,
                "camera_online": self.camera_online(now),
                "camera_url": self.meter.url,
                "last_frame": self.image_time,
                "last_status": self.last_status,
                "reading": r,
                "value_age": (now - r["time"]) if r else None,
                "today_l": today_l,
                "last_hour_l": hour_l,
                "stats": {
                    "uptime": now - self.started,
                    "frames": total,
                    "ok": self.frames["ok"],
                    "rejected": self.frames["rejected"],
                    "unusable": self.frames["unusable"],
                    "fetch_errors": self.frames["fetch_error"],
                    "success_rate": (self.frames["ok"] / total * 100) if total else None,
                    "fetch_ms": (sum(self.fetch_ms) / len(self.fetch_ms)) if self.fetch_ms else None,
                    "fps": fps,
                    "reasons": dict(self.reasons.most_common(5)),
                },
                "last_error": self.last_error,
                "last_error_age": (now - self.last_error_time) if self.last_error_time else None,
                "dial_names": [d.get("name", f"dial {i}") for i, d in enumerate(self.meter.dials)],
            }

    def history_points(self):
        with self.lock:
            return [(t, v) for t, v in self.history]

    def image(self, kind):
        with self.lock:
            return self.raw_jpeg if kind == "raw" else self.annotated_jpeg


def _drum_str(check):
    return "".join("?" if c is None else "+" if c else "!" for c in check)
