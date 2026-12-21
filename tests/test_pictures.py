import csv
import os
import tempfile
import unittest
from datetime import datetime

from watercam.pictures import DailyPicture


def at(day, hour, minute=0):
    return datetime(2026, 12, day, hour, minute).timestamp()


OK = {"ok": True, "drum_alarm": False, "dials": [5, 1, 2, 3], "drum_check": [True] * 5}
BAD = {"ok": False, "reason": "dials disagree", "dials": [5, None, 2, 3]}
REST, ROLL = {"integer": 7, "fraction": 0.5}, {"integer": 7, "fraction": 0.95}


class Pictures(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.p = DailyPicture(self.root, "m")

    def files(self):
        d = os.path.join(self.root, "m")
        return sorted(f for f in os.listdir(d) if f.endswith(".jpg")) if os.path.isdir(d) else []

    def test_one_per_day_also_after_restart(self):
        self.p.offer(b"a", OK, REST, at(1, 0))
        self.p.offer(b"b", OK, REST, at(1, 9))
        DailyPicture(self.root, "m").offer(b"c", OK, REST, at(1, 23))
        self.p.offer(b"d", OK, REST, at(2, 0))
        self.assertEqual(self.files(), ["2026-12-01_000000.jpg", "2026-12-02_000000.jpg"])
        with open(os.path.join(self.root, "m", "2026-12-01_000000.jpg"), "rb") as fh:
            self.assertEqual(fh.read(), b"a")
        with open(os.path.join(self.root, "m", "labels.csv")) as fh:
            self.assertEqual([r["value_m3"] for r in csv.DictReader(fh)], ["7.5000", "7.5000"])

    def test_waits_for_a_good_frame_until_evening(self):
        for res, state in ((None, REST), (BAD, REST), (OK, ROLL), (OK, {**REST, "unsure": [0, 1]})):
            self.p.offer(b"x", res, state, at(1, 12))
        self.assertEqual(self.files(), [])
        self.p.offer(b"x", BAD, REST, at(1, 22))
        self.p.offer(b"x", None, REST, at(2, 22))
        self.assertEqual(len(self.files()), 2)

    def test_a_few_rejected_frames_are_kept(self):
        d = os.path.join(self.root, "m", "rejected")
        for minute in range(0, 600, 5):
            self.p.offer(b"x", BAD, REST, at(1, minute // 60, minute % 60))
        self.assertEqual(len([f for f in os.listdir(d) if f.endswith(".jpg")]), 5)
        DailyPicture(self.root, "m").offer(b"x", None, REST, at(1, 20))  # restarted
        self.assertEqual(len([f for f in os.listdir(d) if f.endswith(".jpg")]), 5)
        self.p.offer(b"x", None, REST, at(2, 1))
        self.assertEqual(len([f for f in os.listdir(d) if f.endswith(".jpg")]), 6)
        self.assertEqual(self.files(), [])

    def test_write_error_is_not_fatal(self):
        open(os.path.join(self.root, "m"), "w").close()
        self.p.offer(b"x", OK, REST, at(1, 12))
        self.assertIsNone(self.p.saved)


if __name__ == "__main__":
    unittest.main()
