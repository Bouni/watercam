"""Keep one camera picture per day and meter as training data.

<dir>/<meter>/2026-12-21_120000.jpg   the JPEG exactly as the camera sent it
<dir>/<meter>/labels.csv              what was read on it
<dir>/<meter>/rejected/               the same for a few frames per day that
                                      could not be read, the difficult cases
"""

import csv
import logging
import os
from datetime import datetime

log = logging.getLogger(__name__)

FIELDS = ["file", "status", "value_m3", "certain", "dials", "drum_check"]
ANY_FRAME_HOUR = 22  # from then on take what there is, rather than nothing
REJECTED_PER_DAY = 5
REJECTED_EVERY = 1800  # s between them, so that they are not all alike
RETRY = 600  # s after a failed write


class DailyPicture:
    def __init__(self, root, name):
        self.dir = os.path.join(root, name)
        self.rejected_dir = os.path.join(self.dir, "rejected")
        self.retry_at = 0.0
        self.saved = max((f[:10] for f in self._pictures(self.dir)), default=None)  # date of the last picture
        names = self._pictures(self.rejected_dir)
        day = max((f[:10] for f in names), default=None)
        self.rejected = (day, sum(f.startswith(day) for f in names) if day else 0)  # date, number
        self.rejected_at = 0.0

    @staticmethod
    def _pictures(path):
        return [f for f in os.listdir(path) if f.endswith(".jpg")] if os.path.isdir(path) else []

    def offer(self, jpeg, res, state, now):
        """Called with every frame; keeps the first good one of the day (read
        without doubt and with the drums at rest) and a few rejected ones."""
        if now < self.retry_at:
            return
        t = datetime.fromtimestamp(now)
        today = t.date().isoformat()
        ok = bool(res and res["ok"])
        try:
            if not ok:
                self._offer_rejected(jpeg, res, state, t, today, now)
            if self.saved != today:
                self._offer_daily(jpeg, res, state, t, today, ok)
        except OSError as e:  # must not disturb the reading of the meter
            self.retry_at = now + RETRY
            log.error("cannot save picture: %s", e)

    def _offer_rejected(self, jpeg, res, state, t, today, now):
        n = self.rejected[1] if self.rejected[0] == today else 0
        if n >= REJECTED_PER_DAY or now - self.rejected_at < REJECTED_EVERY:
            return
        self._save(self.rejected_dir, jpeg, res, state, t, False, False)
        self.rejected, self.rejected_at = (today, n + 1), now

    def _offer_daily(self, jpeg, res, state, t, today, ok):
        certain = ok and not state.get("unsure") and not res["drum_alarm"]
        if not (certain and 0.2 < state["fraction"] < 0.8) and t.hour < ANY_FRAME_HOUR:
            return
        self._save(self.dir, jpeg, res, state, t, ok, certain)
        self.saved = today

    def _save(self, folder, jpeg, res, state, t, ok, certain):
        os.makedirs(folder, exist_ok=True)
        name = f"{t:%Y-%m-%d_%H%M%S}.jpg"
        path = os.path.join(folder, name)
        with open(path + ".tmp", "wb") as fh:
            fh.write(jpeg)
        labels = os.path.join(folder, "labels.csv")
        new = not os.path.exists(labels)
        with open(labels, "a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(FIELDS)
            w.writerow([
                name,
                "ok" if ok else res["reason"] if res else "unusable",
                # the tracked value, not the published one, which may be held
                f"{state['integer'] + state['fraction']:.4f}" if ok else "",
                int(certain),
                " ".join("-" if v is None else f"{v:.2f}" for v in res["dials"]) if res else "",
                "".join({True: "+", False: "!", None: "?"}[c] for c in res["drum_check"]) if ok else "",
            ])
        os.replace(path + ".tmp", path)
        log.info("saved picture %s", path)
