"""Image analysis and value tracking for one water meter.

Per frame:
  * the frame is registered against the meter's reference image (SIFT,
    similarity transform), so small camera bumps do not matter,
  * the red needle of every analog dial is found by turning its known shape
    to the angle that matches the image best,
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
    return fetch_jpeg(url, timeout)[0]


def fetch_jpeg(url, timeout=5):
    """The decoded frame and the JPEG as sent by the camera."""
    with urllib.request.urlopen(_ipv4_url(url), timeout=timeout) as r:
        data = r.read()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError("no JPEG from camera")
    return img, data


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
# The needle is a wedge with a flat tail, the same on every dial. Its outline
# (y, half width) in percent of the dial radius, tip up, pivot at 0/0:
NEEDLE = [(-96, 1.5), (-80, 9), (-60, 19), (-40, 28), (-20, 33), (0, 35), (20, 34), (33, 31)]
NEEDLE_R = 40  # px per dial radius in the images that are compared
NEEDLE_HALF = 52  # half the size of the needle templates
NEEDLE_SHIFT = 1  # px the pivot may be off the configured centre
NEEDLE_MIN_SCORE = 0.55
GLARE = 200  # pixels with all channels above this are ignored


def _needle_templates():
    """Needle at 0..359 degrees, one per column, and the pixels they cover."""
    ss, n = 4, 2 * NEEDLE_HALF  # ss = supersampling
    yy, xx = np.mgrid[:n, :n] - NEEDLE_HALF + 0.5
    idx = np.nonzero((np.hypot(xx, yy) < NEEDLE_R * 1.08).ravel())[0]
    outline = np.array([(w, y) for y, w in NEEDLE] + [(-w, y) for y, w in NEEDLE[::-1]]) * NEEDLE_R / 100
    cols = []
    for deg in range(360):
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        q = outline @ np.array([[c, s], [-s, c]])
        im = np.zeros((n * ss, n * ss), np.uint8)
        cv2.fillPoly(im, [np.round((q + NEEDLE_HALF) * ss).astype(np.int32)], 255)
        im = cv2.resize(im, (n, n), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        cols.append(cv2.GaussianBlur(im, (0, 0), 1).ravel()[idx])
    return np.stack(cols, 1), idx


_templates, _needle_px = _needle_templates()
_templates_sq = _templates ** 2


def needle_value(img, centre, radius):
    """Needle position 0..10 (0 = up, clockwise), match score and pivot of the
    needle of one dial; (None, score, None) if no needle is found.

    The known needle shape is turned around the pivot to the angle where it
    matches the redness of the image best (normalised correlation, pixels in
    glare left out). The whole needle counts, so shade, weak colours or a
    reflection on part of it cost score but hardly turn the result. `centre`
    must be the pivot: a few percent of the radius off and a needle that is
    partly hidden may be read the wrong way round."""
    s = radius / NEEDLE_R
    n, m = 2 * NEEDLE_HALF, NEEDLE_SHIFT
    h = NEEDLE_HALF + m
    M = np.array([[s, 0, centre[0] - (h - 0.5) * s], [0, s, centre[1] - (h - 0.5) * s]], np.float32)
    roi = cv2.warpAffine(img, M, (2 * h, 2 * h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    b, g, r = (x.astype(np.float32) for x in cv2.split(cv2.GaussianBlur(roi, (3, 3), 0)))
    red = (r - np.maximum(g, b)) / (r + g + b + 30)
    glare = cv2.dilate((roi.min(2) > GLARE).astype(np.uint8), np.ones((5, 5), np.uint8))
    shifts = [(x, y) for x in range(-m, m + 1) for y in range(-m, m + 1)]

    def rows(a):
        return np.stack([a[m + y:m + y + n, m + x:m + x + n].ravel()[_needle_px] for x, y in shifts])

    f, w = rows(red), rows(1 - glare.astype(np.float32))
    total = w.sum(1, keepdims=True)
    if total.min() < 0.5 * len(_needle_px):
        return None, 0.0, None
    wf = w * f
    f_mean = wf.sum(1, keepdims=True) / total
    f_var = (wf * f).sum(1, keepdims=True) / total - f_mean ** 2
    t_mean = w @ _templates / total
    t_var = w @ _templates_sq / total - t_mean ** 2
    score = (wf @ _templates / total - f_mean * t_mean) / np.sqrt(np.maximum(f_var * t_var, 1e-12))
    i, k = np.unravel_index(score.argmax(), score.shape)
    best = float(score[i, k])
    if best < NEEDLE_MIN_SCORE:
        return None, best, None
    lo, hi = score[i, (k - 2) % 360], score[i, (k + 2) % 360]  # parabola through the peak
    bend = lo - 2 * best + hi
    deg = k + (float((lo - hi) / bend) if bend < 0 else 0.0)
    pivot = (centre[0] + shifts[i][0] * s, centre[1] + shifts[i][1] * s)
    return deg % 360 / 36, best, pivot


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

    def read(self, feats):
        """The digits the drums clearly show, or None: every drum must match one
        learnt digit at least DRUM_MIN and better than any other by DRUM_MARGIN."""
        if len(self.t) < 2:
            return None
        out = []
        for f in feats:
            sc = {k: float(np.max(np.array(v) @ f)) for k, v in self.t.items()}
            best = max(sc, key=sc.get)
            if sc[best] < DRUM_MIN or any(sc[best] - v < DRUM_MARGIN for k, v in sc.items() if k != best):
                return None
            out.append(best)
        return out

    def pick(self, feats, numbers):
        """Index of the one number (list of digits) the drums clearly show, or
        None. Strict, as digits that were never seen cannot be ruled out."""
        scores = [{k: float(np.max(np.array(v) @ f)) for k, v in self.t.items()} for f in feats]

        def shows(digits):
            for sc, d in zip(scores, digits):
                if sc.get(d, 0) < DRUM_MIN or any(sc[d] - v < DRUM_MARGIN for k, v in sc.items() if k != d):
                    return False
            return True

        hits = [i for i, digits in enumerate(numbers) if shows(digits)]
        return hits[0] if len(hits) == 1 else None


# --------------------------------------------------------------------------- #
# Meter
# --------------------------------------------------------------------------- #
# Frames are accepted directly only if the change fits max_flow over at most
# this many seconds since the last good frame. Without the cap, a few seconds
# of unreadable frames widen the window until a dial misread by one digit
# (+10 L on x0.01) looks plausible. Larger jumps go through the re-sync.
MAX_GAP = 5.0
# Rejected frames that must agree with each other before the tracked value
# follows the dials anyway. They agree if each continues the one before: not
# backwards by more than RESYNC_AGREE m³ and not faster than max_flow. Single
# misreads in between are outvoted.
RESYNC_FRAMES = 30
RESYNC_AGREE = 0.001
# Needle jitter (m³) a frame may differ from the tracked value without being
# rejected. Both this and RESYNC_AGREE suit four dials down to x0.0001; a meter
# read from fewer, coarser dials sets `jitter` and `resync_agree` in its config.
JITTER = 0.0005
# After a gap without usable frames in which more than half a m³ may have
# passed, the fraction alone does not tell the direction. Water only runs
# forward, so the change is counted forward, once this many frames agree.
GAP_FRAMES = 10
# A fraction up to this many m³ behind the value before the gap is taken as a
# correction of an earlier misread, not as almost a whole m³ forward.
GAP_BACK = 0.08
# If water may have run on for most of a m³ since the last accepted value
# (`usual_flow` in the config, default max_flow), the dials alone cannot tell
# how many whole m³ to add. The drums decide then, if every digit matches a
# learnt one at least this well and better than any other digit by the margin.
DRUM_MIN = 0.95
DRUM_MARGIN = 0.03
# If the drums clearly show one number (every digit as above) for this many
# frames in a row while at rest, and it is not the tracked whole m³, the drums
# win: a count that went wrong (missed or doubled wraps, a gap) is corrected.
# Per meter: `drum_frames`, 0 = off.
DRUM_FRAMES = 10
# The published value never goes down (Home Assistant treats the totals as
# total_increasing). If the tracked value falls behind it, e.g. after an
# earlier misread was corrected, the published value is held until the meter
# catches up. Only a manual `set` lowers it.


def short_wrap(dd):
    """Whole m³ to add to a fraction difference for the shortest way round."""
    return 1 if dd < -0.5 else -1 if dd > 0.5 else 0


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
        self.rejects = 0  # rejected frames that agree, minus the outliers
        self.reject_last = None  # (time, fraction) of the last that agreed
        self.seen = self.state["time"] if self.state else None  # last usable frame
        self.gap = 0.0  # s without usable frames, until a value is accepted again
        self.holding = False
        self.flow_lpm = 0.0
        self.mismatch_run = 0
        self.drum_run = (None, 0)  # (digits the drums clearly showed, frames in a row)

    def set_integer(self, integer):
        """Correct the tracked whole m³ (e.g. after an outage)."""
        if self.state is None:
            self.cfg["initial_value"] = int(integer)
        else:
            self.state["integer"] = int(integer)
            # a manual correction may go down: do not hold the old value
            self.state.pop("published", None)
            self.state.pop("unsure", None)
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
        vals, scores, centres = [], [], []
        for d in self.dials:
            v, score, pivot = needle_value(warped, d["center"], d["radius"])
            vals.append(v)
            scores.append(score)
            centres.append(pivot)
        cells = []
        x_list, (y0, y1), hw = self.drums["x"], self.drums["y"], self.drums["half_width"]
        for x in x_list:
            cells.append(warped[y0:y1, x - hw:x + hw])
        return {"warped": warped, "inliers": inliers, "dials": vals, "scores": scores, "needles": centres,
                "drum_feats": [drum_features(c) for c in cells]}

    # -- value tracking ---------------------------------------------------- #
    def _vote(self, frac, now, max_flow):
        """Count a rejected frame; True if it continues the previous ones."""
        if self.reject_last is not None:
            t, last = self.reject_last
            step = (frac - last + 0.5) % 1 - 0.5
            agree = self.cfg.get("resync_agree", RESYNC_AGREE)
            if not -agree <= step <= max_flow * (now - t) / 3600 + agree:
                self.rejects -= 1
                if self.rejects > 0:
                    return False
                self.rejects = 0
        self.rejects += 1
        self.reject_last = (now, frac)
        return True

    def _digits(self, integer):
        n = len(self.drums["x"])
        return [int(c) for c in f"{integer:0{n}d}"[-n:]]

    def _turns(self, frac, gap):
        """Whole m³ to add when the value follows the dials after `gap` seconds
        without an accepted frame: (best guess, lowest, highest possible)."""
        dd = frac - self.state["fraction"]
        short = short_wrap(dd)
        most = self.cfg.get("usual_flow", self.cfg.get("max_flow", 5.0)) * gap / 3600
        high = max(short, math.floor(most - dd))
        # water only runs forward; a little behind is a corrected misread
        return (short + 1 if high > short and dd + short < -GAP_BACK else short), short, high

    def _settle(self, feats):
        """Let the drums decide the whole m³ that a long gap left open."""
        lo, hi = self.state["unsure"]
        turns = range(lo, hi + 1)
        i = self.templates.pick(feats, [self._digits(self.state["integer"] + t) for t in turns])
        if i is None:
            return
        del self.state["unsure"]
        if turns[i]:
            self.state["integer"] += turns[i]
            self.history = []  # says nothing about the flow
        log.warning("%s: drums show %d whole m³ after the gap (%+d)", self.name, self.state["integer"], turns[i])

    def _follow_drums(self, feats):
        """Set the whole m³ to what the drums show once they have shown it
        clearly for `drum_frames` frames in a row."""
        need = self.cfg.get("drum_frames", DRUM_FRAMES)
        shown = self.templates.read(feats) if need else None
        if shown is None:
            self.drum_run = (None, 0)
            return
        last, run = self.drum_run
        run = run + 1 if shown == last else 1
        self.drum_run = (shown, run)
        integer = self.state["integer"]
        if shown == self._digits(integer) or run < need:
            return
        span = 10 ** len(shown)
        new = integer - integer % span + int("".join(map(str, shown)))
        log.warning("%s: drums show %d for %d frames, not the tracked %d: following them (%+d m³)",
                    self.name, new, run, integer, new - integer)
        self.state["integer"] = new
        self.state.pop("unsure", None)
        self.history = []  # the jump says nothing about the flow
        self.drum_run = (None, 0)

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
            # Frames that are read but rejected still show which way the dials
            # turn; only a time without any usable frame hides it.
            unseen = now - (self.seen if self.seen is not None else self.state["time"])
            self.seen = now
            if max_flow * unseen / 3600 >= 0.5:
                self.gap, self.rejects, self.reject_last = gap, 0, None
            max_change = max_flow * min(gap, MAX_GAP) / 3600
            jitter = self.cfg.get("jitter", JITTER)
            # litres expected from the current flow, to choose between candidates
            expected = max(0.0, self.flow_lpm) / 60 * gap / 1000
            best = None
            for frac_c, score_c, dropped_c in cands:
                dd = frac_c - self.state["fraction"]
                wrap_c = 1 if dd < -0.5 else -1 if dd > 0.5 else 0
                change_c = dd + wrap_c
                if not -jitter <= change_c <= max_change + jitter:
                    continue
                cost = score_c + 0.5 * abs(change_c - expected) * 1000  # 0.5 per litre off
                if best is None or cost < best[0]:
                    best = (cost, frac_c, score_c, dropped_c, wrap_c, change_c)
            resync = False
            if best is None:
                # one bad frame must not move the value; but if the dials keep
                # agreeing on a different value, follow them
                frac, disagreement, dropped = cands[0]
                agrees = self._vote(frac, now, max_flow)
                dd = frac - self.state["fraction"]
                wrap, low, high = self._turns(frac, gap)
                change = dd + wrap
                if not agrees or self.rejects < (GAP_FRAMES if self.gap else RESYNC_FRAMES):
                    return {"ok": False, "reason": f"implausible change {change * 1000:+.1f} L", **a}
                log.warning("%s: re-synchronised after %.0fs without reading (%+.1f L)",
                            self.name, gap, change * 1000)
                if high > low:
                    lo, hi = self.state.get("unsure") or (0, 0)
                    self.state["unsure"] = [lo + low - wrap, hi + high - wrap]
                    log.warning("%s: whole m³ uncertain (%d to %d) until the drums are clear", self.name,
                                *(self.state["integer"] + wrap + u for u in self.state["unsure"]))
                resync = True
            else:
                _, frac, disagreement, dropped, wrap, change = best
                if dropped == len(self.dials) - 1 and abs(change) < 0.001 or change < 0:
                    # without the finest dial the value is only good to ~1 L, and
                    # tiny negative changes are needle jitter: keep the old value
                    frac, wrap = self.state["fraction"], 0
            self.rejects = 0
            self.reject_last = None
            self.gap = 0.0
            self.state["integer"] += wrap
            self.state["fraction"] = frac
            self.state["time"] = now
            if resync:
                # the jump says nothing about the flow: start the flow window afresh
                self.history = []

        if self.state.get("unsure") and 0.2 < frac < 0.8:
            self._settle(a["drum_feats"])
        if 0.2 < frac < 0.8:
            self._follow_drums(a["drum_feats"])
        integer = self.state["integer"]
        tracked = integer + frac
        published = self.state.get("published")
        value = tracked if published is None else max(tracked, published)
        if value - tracked > 0.15:
            if not self.holding:
                log.warning("%s: tracked value %.4f is %.0f L behind the published %.4f, holding that",
                            self.name, tracked, (value - tracked) * 1000, value)
            self.holding = True
        else:
            self.holding = False
        self.state["published"] = value
        self._save_state()

        digits = self._digits(integer)
        # drums only show clean digits away from the roll-over
        check = [None] * len(digits)
        if 0.2 < frac < 0.8:
            check = self.templates.check(a["drum_feats"], digits)
            # Learn only while the count is trusted. Otherwise a wrong count
            # teaches wrong digits, and the drums then confirm it.
            if False not in check and not self.state.get("unsure"):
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
