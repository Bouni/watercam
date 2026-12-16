"""Image analysis and value tracking for one water meter.

Per frame:
  * the frame is registered against the meter's reference image (SIFT,
    similarity transform), so small camera bumps do not matter,
  * the red needle of every analog dial is located by colour; its direction
    is taken from the wedge shape (the narrow end is the tip),
  * the dials are combined coarse <- fine so they agree with each other, which
    gives the fraction of a m³ to 0.1 litre,
  * whole m³ are tracked: every time the fraction wraps 0.99 -> 0.00 the count
    goes up by one, starting at `initial_value`, kept in <data>/<meter>.json,
  * the digit drums are a cross-check: while the meter runs, images of each
    drum are stored as templates for the digit it must show; once templates
    exist they are compared with the tracked value.
"""

import json
import logging
import math
import os
import socket
import time
import urllib.parse
import urllib.request

import cv2
import numpy as np

log = logging.getLogger(__name__)

_clahe = cv2.createCLAHE(2.0, (8, 8))
_clahe4 = cv2.createCLAHE(2.0, (4, 4))


# --------------------------------------------------------------------------- #
# Camera
# --------------------------------------------------------------------------- #
_ip_cache = {}


def _ipv4_url(url):
    """Replace the host name by its IPv4 address. A plain lookup of an mDNS
    name (*.local) waits ~5 s for an IPv6 answer that never comes."""
    p = urllib.parse.urlsplit(url)
    host = p.hostname
    hit = _ip_cache.get(host)
    if hit is None or time.time() - hit[1] > 60:
        try:
            ip = socket.getaddrinfo(host, p.port or 80, socket.AF_INET, socket.SOCK_STREAM)[0][4][0]
            _ip_cache[host] = hit = (ip, time.time())
        except socket.gaierror:
            if hit is None:
                raise
            # mDNS answers from the ESP32 are flaky: keep using the last address
    netloc = hit[0] + (f":{p.port}" if p.port else "")
    return urllib.parse.urlunsplit(p._replace(netloc=netloc))


def fetch(url, timeout=5):
    with urllib.request.urlopen(_ipv4_url(url), timeout=timeout) as r:
        data = r.read()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError("no JPEG from camera")
    return img


# --------------------------------------------------------------------------- #
# Registration
# --------------------------------------------------------------------------- #
class Aligner:
    def __init__(self, ref_bgr):
        self.size = (ref_bgr.shape[1], ref_bgr.shape[0])
        g = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
        # LED reflections move with the camera, not with the meter: no features there
        mask = cv2.erode((g < 245).astype(np.uint8) * 255, np.ones((9, 9), np.uint8))
        self.sift = cv2.SIFT_create(3000)
        self.bf = cv2.BFMatcher()
        self.kp, self.des = self.sift.detectAndCompute(_clahe.apply(g), mask)

    def align(self, img):
        g = _clahe.apply(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        k, d = self.sift.detectAndCompute(g, None)
        if d is None or len(k) < 10:
            return None, 0
        good = [a for a, b in self.bf.knnMatch(d, self.des, k=2) if a.distance < 0.75 * b.distance]
        if len(good) < 12:
            return None, len(good)
        src = np.float32([k[m.queryIdx].pt for m in good])
        dst = np.float32([self.kp[m.trainIdx].pt for m in good])
        M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3)
        n = int(inl.sum()) if inl is not None else 0
        if M is None or n < 12:
            return None, n
        return cv2.warpAffine(img, M, self.size), n


# --------------------------------------------------------------------------- #
# Dials
# --------------------------------------------------------------------------- #
def needle_value(roi):
    """Needle position 0..10 (0 = up, clockwise), pixel count and centre of the
    needle in ROI coordinates; (None, area, None) if no needle is found."""
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = (((h < 20) | (h > 170)) & (s > 130) & (v > 35)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None, 0, None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    area = int(st[k, cv2.CC_STAT_AREA])
    if area < 150:
        return None, area, None
    ys, xs = np.nonzero(lab == k)
    P = np.stack([xs, ys], 1).astype(float)
    centre = P.mean(0)
    P -= centre
    _, vec = np.linalg.eigh(np.cov(P.T))
    axis, side = vec[:, 1], vec[:, 0]
    t, w = P @ axis, np.abs(P @ side)
    # The tip is the end that reaches farther from the pivot (the ROI centre).
    # This holds even when a reflection washes out the tail and the visible
    # part loses its wedge shape. Only if both ends reach about equally far
    # fall back to the shape: the tip is the narrow end of the wedge.
    r = roi.shape[0] / 2
    tp = (P + centre - (r, r)) @ axis  # along the axis, measured from the pivot
    fwd, back = np.percentile(tp, 98), -np.percentile(tp, 2)
    if abs(fwd - back) > 0.15 * r:
        if back > fwd:
            axis = -axis
    elif w[t < np.percentile(t, 20)].mean() < w[t > np.percentile(t, 80)].mean():
        axis = -axis
    ang = math.degrees(math.atan2(axis[0], -axis[1])) % 360
    return ang / 36.0, area, (float(centre[0]), float(centre[1]))


def _combine(vals, tol):
    """vals coarse -> fine, None = dial not usable; tol = allowed deviation per
    dial. Returns (fraction in [0,1), score, positions) or None. score <= 1
    means every dial agrees with the finer ones within its tolerance;
    positions[i] is the resulting exact position of dial i. A missing dial's
    digit is taken from the next coarser dial; the coarsest must be present."""
    if vals[0] is None:
        return None
    known = [i for i, v in enumerate(vals) if v is not None]
    i0 = known[-1]
    v = vals[i0]  # position of the finest usable dial, 0..10
    pos = [None] * len(vals)
    pos[i0] = v
    score = 0.0
    for i in range(i0 - 1, -1, -1):
        expect = v / 10
        if vals[i] is None:
            j = max(k for k in known if k < i)
            est = (vals[j] * 10 ** (i - j)) % 10
            d = round(est - expect) % 10
        else:
            d = round(vals[i] - expect) % 10
            diff = (vals[i] - (d + expect) + 5) % 10 - 5
            score = max(score, abs(diff) / tol[i])
        v = d + expect
        pos[i] = v
    return v / 10, score, pos


def combine_dials(vals, tol):
    """Candidate fractions of the next-higher unit from dial positions
    (coarse -> fine), best first: list of (fraction, score, dropped dial).

    If the dials do not agree, each dial except the coarsest is left out in
    turn (e.g. its needle is under a reflection). The digit of a left-out dial
    is inferred from its coarser neighbour, which can be off by one near a
    digit boundary, so the neighbouring digits are offered as candidates too.
    Only candidates with score <= 1 are returned."""
    vals = list(vals)
    out = []
    full = _combine(vals, tol)
    if full is not None and full[1] <= 1:
        out.append((full[0], full[1], None))
    else:
        for i in range(1, len(vals)):
            trial = vals[:i] + [None] + vals[i + 1:]
            r = _combine(trial, tol)
            if r is None:
                continue
            if r[2][i] is None:  # finest dial left out: nothing finer to place it
                if r[1] <= 1:
                    out.append((r[0], r[1], i))
                continue
            for k in (0, -1, 1):
                forced = list(trial)
                forced[i] = (r[2][i] + k) % 10  # as if this dial had been read exactly
                f = _combine(forced, tol)
                if f is not None and f[1] <= 1:
                    out.append((f[0], f[1] + 0.25 * abs(k), i))
    out.sort(key=lambda c: c[1])
    return out


# --------------------------------------------------------------------------- #
# Drum cross-check (templates learnt from the tracked value)
# --------------------------------------------------------------------------- #
def drum_features(cell):
    g = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (32, 48), interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(_clahe4.apply(g).astype(np.float32), (3, 3), 0)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)
    b = np.minimum(((np.arctan2(gy, gx) % np.pi) / np.pi * 9).astype(int), 8)
    hist = np.stack([(mag * (b == k)).reshape(6, 8, 4, 8).sum((1, 3)) for k in range(9)], -1)
    f = np.sqrt(hist).ravel()
    return f / (np.linalg.norm(f) + 1e-6)


class DrumTemplates:
    MAX_PER_DIGIT = 40

    def __init__(self, path):
        self.path = path
        self.t = {}
        if os.path.exists(path):
            d = np.load(path)
            self.t = {int(k): list(d[k]) for k in d.files}
        self.last_add = 0.0

    def save(self):
        np.savez_compressed(self.path, **{str(k): np.array(v) for k, v in self.t.items()})

    def add(self, feats, digits, now):
        if now - self.last_add < 300:  # one sample per 5 min keeps them diverse
            return
        self.last_add = now
        for f, d in zip(feats, digits):
            lst = self.t.setdefault(d, [])
            lst.append(f)
            del lst[:-self.MAX_PER_DIGIT]
        self.save()

    def check(self, feats, digits):
        """Per drum: True (looks like expected digit), False (looks like another
        known digit), None (not enough templates to tell)."""
        out = []
        for f, d in zip(feats, digits):
            if d not in self.t or len(self.t) < 2:
                out.append(None)
                continue
            score = {k: float(np.max(np.array(v) @ f)) for k, v in self.t.items()}
            best = max(score, key=score.get)
            out.append(best == d or score[best] - score[d] < 0.05)
        return out


# --------------------------------------------------------------------------- #
# Meter
# --------------------------------------------------------------------------- #
# Frames are accepted directly only if the change fits max_flow over at most
# this many seconds since the last good frame. Without the cap, a few seconds
# of unreadable frames widen the window until a dial misread by one digit
# (+10 L on x0.01) looks plausible. Larger jumps go through the re-sync.
MAX_GAP = 5.0
# Rejected frames in a row, all agreeing within RESYNC_AGREE m³, before the
# tracked value follows the dials anyway.
RESYNC_FRAMES = 30
RESYNC_AGREE = 0.001
# The published value never goes down (Home Assistant treats the totals as
# total_increasing). If the tracked value falls behind it, e.g. after an
# earlier misread was corrected, the published value is held until the meter
# catches up, unless it is more than this far behind (then something else is
# wrong and the tracked value is published as is).
MAX_HOLD = 0.15


class Meter:
    def __init__(self, name, cfg, config_dir, data_dir):
        self.name = name
        self.cfg = cfg
        self.url = cfg["url"]
        self.title = cfg.get("title", name)
        ref_path = os.path.join(config_dir, cfg["reference"])
        ref = cv2.imread(ref_path)
        if ref is None:
            raise SystemExit(f"{name}: reference image {ref_path} missing (python -m watercam setup {name})")
        self.aligner = Aligner(ref)
        self.dials = cfg["dials"]  # coarse -> fine
        self.drums = cfg["drums"]
        os.makedirs(data_dir, exist_ok=True)
        self.state_path = os.path.join(data_dir, f"{name}.json")
        self.state = None
        if os.path.exists(self.state_path):
            with open(self.state_path) as fh:
                self.state = json.load(fh)
        self.templates = DrumTemplates(os.path.join(data_dir, f"{name}_drums.npz"))
        self.history = []  # (time, value) for flow rate
        self.rejects = 0
        self.reject_frac = None  # fraction the rejected frames agree on
        self.flow_lpm = 0.0
        self.mismatch_run = 0

    def set_integer(self, integer):
        """Correct the tracked whole m³ (e.g. after an outage)."""
        if self.state is None:
            self.cfg["initial_value"] = int(integer)
        else:
            self.state["integer"] = int(integer)
            # a manual correction may go down: do not hold the old value
            self.state.pop("published", None)
            self.history = []
            self._save_state()

    def _save_state(self):
        with open(self.state_path + ".tmp", "w") as fh:
            json.dump(self.state, fh)
        os.replace(self.state_path + ".tmp", self.state_path)

    # -- image analysis ---------------------------------------------------- #
    def analyse(self, img):
        warped, inliers = self.aligner.align(img)
        if warped is None:
            return None
        vals, areas, centres = [], [], []
        for d in self.dials:
            cx, cy = d["center"]
            r = d["radius"]
            v, a, c = needle_value(warped[cy - r:cy + r, cx - r:cx + r])
            vals.append(v)
            areas.append(a)
            centres.append(None if c is None else (cx - r + c[0], cy - r + c[1]))
        cells = []
        x_list, (y0, y1), hw = self.drums["x"], self.drums["y"], self.drums["half_width"]
        for x in x_list:
            cells.append(warped[y0:y1, x - hw:x + hw])
        return {"warped": warped, "inliers": inliers, "dials": vals, "areas": areas, "needles": centres,
                "drum_feats": [drum_features(c) for c in cells]}

    # -- value tracking ---------------------------------------------------- #
    def update(self, a, now):
        if a is None or any(v is None for v in a["dials"]):
            return None
        tol = [d.get("tolerance", 0.15) for d in self.dials]
        cands = combine_dials(a["dials"], tol)
        if not cands:  # dials do not agree: bad frame (glare, motion)
            return {"ok": False, "reason": "dials disagree", **a}
        if self.state is None:
            init = self.cfg.get("initial_value")
            if init is None:
                raise SystemExit(f"{self.name}: set initial_value (whole m³ on the drums) in the config")
            frac, disagreement, dropped = cands[0]
            self.state = {"integer": int(init), "fraction": frac, "time": now}
        else:
            gap = now - self.state["time"]
            max_flow = self.cfg.get("max_flow", 5.0)
            max_change = max_flow * min(gap, MAX_GAP) / 3600
            # litres expected from the current flow, to choose between candidates
            expected = max(0.0, self.flow_lpm) / 60 * gap / 1000
            best = None
            for frac_c, score_c, dropped_c in cands:
                dd = frac_c - self.state["fraction"]
                wrap_c = 1 if dd < -0.5 else -1 if dd > 0.5 else 0
                change_c = dd + wrap_c
                if not -0.0005 <= change_c <= max_change + 0.0005:
                    continue
                cost = score_c + 0.5 * abs(change_c - expected) * 1000  # 0.5 per litre off
                if best is None or cost < best[0]:
                    best = (cost, frac_c, score_c, dropped_c, wrap_c, change_c)
            resync = False
            if best is None and max_flow * gap / 3600 < 0.5:
                # one bad frame must not move the value; but if the dials keep
                # agreeing on a different value, follow them
                frac, disagreement, dropped = cands[0]
                same = self.reject_frac is not None and abs(
                    (frac - self.reject_frac + 0.5) % 1 - 0.5) <= RESYNC_AGREE
                self.rejects = self.rejects + 1 if same else 1
                self.reject_frac = frac
                dd = frac - self.state["fraction"]
                change = dd + (1 if dd < -0.5 else -1 if dd > 0.5 else 0)
                if self.rejects < RESYNC_FRAMES:
                    return {"ok": False, "reason": f"implausible change {change * 1000:+.1f} L", **a}
                log.warning("%s: re-synchronised fraction after %d rejected frames (%+.1f L)",
                            self.name, self.rejects, change * 1000)
                wrap = 1 if dd < -0.5 else -1 if dd > 0.5 else 0
                resync = True
            elif best is None:
                log.warning("%s: %.0fs without reading, whole m³ may be off (drum check will tell)",
                            self.name, gap)
                frac, disagreement, dropped = cands[0]
                dd = frac - self.state["fraction"]
                wrap = 1 if dd < -0.5 else -1 if dd > 0.5 else 0
                resync = True
            else:
                _, frac, disagreement, dropped, wrap, change = best
                if dropped == len(self.dials) - 1 and abs(change) < 0.001 or change < 0:
                    # without the finest dial the value is only good to ~1 L, and
                    # tiny negative changes are needle jitter: keep the old value
                    frac, wrap = self.state["fraction"], 0
            self.rejects = 0
            self.reject_frac = None
            self.state["integer"] += wrap
            self.state["fraction"] = frac
            self.state["time"] = now
            if resync:
                # the jump says nothing about the flow: start the flow window afresh
                self.history = []

        integer = self.state["integer"]
        tracked = integer + frac
        published = self.state.get("published")
        value = tracked
        if published is not None and tracked < published:
            if published - tracked <= MAX_HOLD:
                value = published
            else:
                log.warning("%s: tracked value %.4f is %.0f L behind the published %.4f, publishing it anyway",
                            self.name, tracked, (published - tracked) * 1000, published)
                self.history = []
        self.state["published"] = value
        self._save_state()

        n_drums = len(self.drums["x"])
        digits = [int(c) for c in f"{integer:0{n_drums}d}"[-n_drums:]]
        # drums only show clean digits away from the roll-over
        check = [None] * n_drums
        if 0.2 < frac < 0.8:
            check = self.templates.check(a["drum_feats"], digits)
            self.templates.add(a["drum_feats"], digits, now)
        bad = [i for i, c in enumerate(check) if c is False]
        self.mismatch_run = self.mismatch_run + 1 if bad else 0

        self.history.append((now, value))
        self.history = [(t, v) for t, v in self.history if now - t <= 60]
        t0, v0 = self.history[0]
        flow = (value - v0) / (now - t0) * 60000 if now - t0 >= 5 else 0.0  # L/min
        flow = max(0.0, flow)  # the published value never goes down; avoid -0.0
        self.flow_lpm = flow

        return {"ok": True, "value": value, "flow_lpm": flow, "disagreement": disagreement, "dropped": dropped,
                "drum_check": check, "drum_alarm": self.mismatch_run >= 30, **a}


def annotate(meter, res):
    img = res["warped"].copy()
    for d, v, nc in zip(meter.dials, res["dials"], res["needles"]):
        (cx, cy), r = d["center"], d["radius"]
        cv2.circle(img, (cx, cy), r, (255, 255, 0), 1)
        if v is not None:
            # arrow along the needle, from its tail end to its tip
            a = math.radians(v * 36)
            dx, dy = math.sin(a) * r * 0.6, -math.cos(a) * r * 0.6
            cv2.arrowedLine(img, (int(nc[0] - dx), int(nc[1] - dy)), (int(nc[0] + dx), int(nc[1] + dy)),
                            (255, 0, 255), 2, tipLength=0.3)
            cv2.putText(img, f"{v:.2f}", (cx - r, cy - r - 4), 0, 0.5, (255, 255, 0), 1)
    (y0, y1), hw = meter.drums["y"], meter.drums["half_width"]
    checks = res.get("drum_check") or [None] * len(meter.drums["x"])
    for x, c in zip(meter.drums["x"], checks):
        col = (0, 255, 0) if c else (0, 0, 255) if c is False else (200, 200, 200)
        cv2.rectangle(img, (x - hw, y0), (x + hw, y1), col, 1)
    txt = f"{res['value']:.4f} m3  {res['flow_lpm']:.2f} L/min" if res.get("ok") else res.get("reason", "")
    cv2.putText(img, txt, (10, 30), 0, 0.9, (255, 255, 255), 2)
    return img
