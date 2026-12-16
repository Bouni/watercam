#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "opencv-python-headless"]
# ///
"""Read the Werner Schulz water meter from the camera snapshots.

The camera moves a little between installations, so every frame is first
registered against a reference frame (SIFT + similarity transform). The five
digit drums are then cropped at fixed positions and classified with a
nearest-neighbour classifier on gradient-histogram features.

Single frames are often ambiguous (glare, condensation bubbles, half-turned
drums). In batch mode the readings of all frames are decoded together: the
meter never runs backwards and cannot rise faster than MAX_FLOW, so the decoder
picks the most likely non-decreasing sequence and flags frames that do not fit.

The two analog dials (x0.1 ... x0.0001 m³) are not read: they are cut off by
the bottom of the frame and their red needles are invisible under the IR light.

Usage:
    ./watermeter.py read IMAGE...                   # read single images
    ./watermeter.py batch DIR_OR_IMAGE... -o out.csv

batch CSV columns: value_m3 is the decoded reading; status is ok (single-frame
read agrees), corrected (decoder overrode a misread digit), rejected (frame
does not fit the sequence, value_m3 = last good value) or unreadable (black
frame / alignment failed). min_digit_conf below ~0.3 means at least one drum
was hidden (glare, condensation) and that digit was inferred from neighbours.
"""

import argparse
import csv
import glob
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "watermeter_model.npz")

# Geometry in reference-frame coordinates
DIGIT_X = [484, 562, 640, 718, 796]  # drum centres
CELL_Y0, CELL_Y1 = 296, 376
CELL_HALF_W = 26
FRAME_SIZE = (1280, 720)

MAX_FLOW = 12.0  # m³/h, Qmax of a Qn 6 meter
MIN_INLIERS = 12

_clahe8 = cv2.createCLAHE(2.0, (8, 8))
_clahe4 = cv2.createCLAHE(2.0, (4, 4))


# --------------------------------------------------------------------------- #
# Image -> digit cells
# --------------------------------------------------------------------------- #
class Aligner:
    def __init__(self, ref_gray):
        self.sift = cv2.SIFT_create(4000)
        self.bf = cv2.BFMatcher()
        ref = _clahe8.apply(ref_gray)
        mask = np.zeros_like(ref)
        cv2.circle(mask, (640, 330), 330, 255, -1)
        self.kp, self.des = self.sift.detectAndCompute(ref, mask)

    def align(self, gray):
        """Return (warped frame, inlier count) or (None, 0)."""
        if gray.mean() < 20:  # black / failed capture
            return None, 0
        k, d = self.sift.detectAndCompute(_clahe8.apply(gray), None)
        if d is None or len(k) < 10:
            return None, 0
        good = [a for a, b in self.bf.knnMatch(d, self.des, k=2) if a.distance < 0.75 * b.distance]
        if len(good) < MIN_INLIERS:
            return None, 0
        src = np.float32([k[m.queryIdx].pt for m in good])
        dst = np.float32([self.kp[m.trainIdx].pt for m in good])
        M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4)
        n = int(inl.sum()) if inl is not None else 0
        if M is None or n < MIN_INLIERS:
            return None, n
        scale = np.hypot(M[0, 0], M[0, 1])
        if not 0.8 < scale < 1.25:
            return None, n
        return cv2.warpAffine(gray, M, FRAME_SIZE), n


def cut_cells(warped):
    return np.stack([warped[CELL_Y0:CELL_Y1, x - CELL_HALF_W:x + CELL_HALF_W] for x in DIGIT_X])


def features(cell):
    """Square-rooted histogram of oriented gradients, 6x4 blocks x 9 bins."""
    g = cv2.resize(cell, (32, 48), interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(_clahe4.apply(g).astype(np.float32), (3, 3), 0)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)
    b = np.minimum(((np.arctan2(gy, gx) % np.pi) / np.pi * 9).astype(int), 8)
    h = np.stack([(mag * (b == k)).reshape(6, 8, 4, 8).sum((1, 3)) for k in range(9)], -1)
    v = np.sqrt(h).ravel()
    return v / (np.linalg.norm(v) + 1e-6)


# --------------------------------------------------------------------------- #
# Classifier
# --------------------------------------------------------------------------- #
class Model:
    def __init__(self, path=MODEL):
        m = np.load(path)
        self.ref = m["ref"]
        self.V = m["V"].astype(np.float32)  # training features
        self.Y = m["Y"]  # training labels 0..9, 10 = digit hidden (glare)
        self.temp = float(m["temp"]) if "temp" in m else 40.0

    def probs(self, cells):
        """cells: (n,H,W) -> (n,10) class probabilities."""
        F = np.stack([features(c) for c in cells])
        S = F @ self.V.T
        sc = np.full((len(F), 11), -1.0, np.float32)
        for d in range(11):
            sel = self.Y == d
            if sel.any():
                # mean of the 3 best matches of each class: robust against single outliers
                top = np.sort(S[:, sel], axis=1)[:, -3:]
                sc[:, d] = top.mean(1)
        z = (sc - sc.max(1, keepdims=True)) * self.temp
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        # "hidden" says nothing about the digit: spread its mass evenly
        return p[:, :10] + p[:, 10:] / 10


# --------------------------------------------------------------------------- #
# Per-file processing (worker)
# --------------------------------------------------------------------------- #
_worker = {}


def _init_worker(model_path):
    m = Model(model_path)
    _worker["model"] = m
    _worker["aligner"] = Aligner(m.ref)


def _process(path):
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return path, None, None, 0
    warped, n = _worker["aligner"].align(gray)
    if warped is None:
        return path, None, None, n
    cells = cut_cells(warped)
    return path, cells, _worker["model"].probs(cells), n


TS_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})")


def timestamp(path):
    m = TS_RE.search(os.path.basename(path))
    if m:
        return datetime(*map(int, m.groups()))
    return datetime.fromtimestamp(os.path.getmtime(path))


def collect(paths):
    out = []
    for p in paths:
        if os.path.isdir(p):
            out += glob.glob(os.path.join(p, "**", "*.png"), recursive=True)
            out += glob.glob(os.path.join(p, "**", "*.jpg"), recursive=True)
        else:
            out.append(p)
    out = {os.path.normpath(os.path.abspath(p)) for p in out}
    return sorted(out, key=timestamp)


def run(files, model_path=MODEL, jobs=None):
    with ProcessPoolExecutor(jobs, initializer=_init_worker, initargs=(model_path,)) as ex:
        for i, r in enumerate(ex.map(_process, files, chunksize=8)):
            if sys.stderr.isatty() and i % 50 == 0:
                print(f"\r{i}/{len(files)}", end="", file=sys.stderr)
            yield r
    if sys.stderr.isatty():
        print(f"\r{len(files)}/{len(files)}", file=sys.stderr)


# --------------------------------------------------------------------------- #
# Sequence decoding
# --------------------------------------------------------------------------- #
def candidates(P, k=8):
    """The k most likely readings for one frame from per-digit probabilities P (5,10)."""
    lp = -np.log(P + 1e-9)
    vals, costs = np.zeros(1, np.int64), np.zeros(1)
    for d in range(5):
        top = np.argsort(lp[d])[:3]
        vals = (vals[:, None] * 10 + top[None, :]).ravel()
        costs = (costs[:, None] + lp[d, top][None, :]).ravel()
        o = np.argsort(costs)[:k * 4]
        vals, costs = vals[o], costs[o]
    o = np.argsort(costs)[:k]
    return vals[o], costs[o]


def emission(P, vals, cap):
    """Cost of frame with digit probabilities P showing each of vals (capped = outlier)."""
    lp = -np.log(P + 1e-9)
    c = np.zeros(len(vals))
    for d in range(5):
        c += lp[d, (vals // 10 ** (4 - d)) % 10]
    return np.minimum(c, cap)


def _range_argmin(a, lo, hi):
    """argmin of a[lo:hi] for many ranges (sparse table). Empty range -> (inf, -1)."""
    n = len(a)
    tables = [np.arange(n)]
    k = 1
    while 2 * k <= n:
        prev = tables[-1]
        left, right = prev[:-k], prev[k:]
        tables.append(np.where(a[left] <= a[right], left, right))
        k *= 2
    length = hi - lo
    ok = length > 0
    lev = np.zeros(len(lo), np.int64)
    lev[ok] = np.floor(np.log2(length[ok])).astype(np.int64)
    arg = np.full(len(lo), -1)
    for L in np.unique(lev[ok]):
        m = ok & (lev == L)
        tab = tables[L]
        i1 = tab[lo[m]]
        i2 = tab[hi[m] - (1 << L)]
        arg[m] = np.where(a[i1] <= a[i2], i1, i2)
    val = np.where(ok, a[np.maximum(arg, 0)], np.inf)
    return val, arg


def decode(times, probs, radius=150, cap=8.0, reset=2000.0, max_flow=MAX_FLOW):
    """Most likely non-decreasing reading sequence (monotone HMM).

    Every frame either supports the current value (cost -log p) or is an
    outlier (fixed cost `cap`). The state pool of frame i is the union of the
    candidate readings of the frames within `radius`. A drop of the reading
    (e.g. meter replaced) is possible but costs `reset`.
    Returns per frame (value or None if the frame is an outlier/unreadable).
    """
    idx = [i for i, p in enumerate(probs) if p is not None]
    n = len(idx)
    if n == 0:
        return [None] * len(probs)
    cand = [candidates(probs[i])[0] for i in idx]
    pools, costs, backs = [], [], []
    for t in range(n):
        pool = np.unique(np.concatenate(cand[max(0, t - radius):t + radius + 1]))
        e = emission(probs[idx[t]], pool, cap)
        if t == 0:
            c, bk = e, np.full(len(pool), -1)
        else:
            pp, pc = pools[-1], costs[-1]
            # best predecessor u with v - max_inc <= u <= v (meter never runs backwards
            # and cannot rise faster than max_flow)
            max_inc = max_flow * (times[idx[t]] - times[idx[t - 1]]).total_seconds() / 3600 + 1
            lo = np.searchsorted(pp, pool - max_inc, side="left")
            hi = np.searchsorted(pp, pool, side="right")  # exclusive
            best, bk = _range_argmin(pc, lo, hi)
            g = int(pc.argmin())
            r = pc[g] + reset
            use_reset = r < best
            best = np.where(use_reset, r, best)
            bk = np.where(use_reset, g, bk)
            c = e + best
        pools.append(pool)
        costs.append(c)
        backs.append(bk)
    out = [None] * len(probs)
    s = int(costs[-1].argmin())
    for t in range(n - 1, -1, -1):
        v = int(pools[t][s])
        if emission(probs[idx[t]], np.array([v]), cap)[0] < cap:
            out[idx[t]] = v
        s = int(backs[t][s])
    return out


def raw_reading(P):
    return int("".join(str(d) for d in P.argmax(1)))


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def cmd_read(args):
    files = collect(args.images)
    for path, cells, P, n in run(files, args.model, args.jobs):
        if P is None:
            print(f"{path}\tFAILED (alignment inliers={n})")
            continue
        conf = P.max(1)
        digits = "".join(str(d) if c >= 0.2 else "?" for d, c in zip(P.argmax(1), conf))
        print(f"{path}\t{digits}\tconfidence " + " ".join(f"{c:.2f}" for c in conf))


def cmd_batch(args):
    files = collect(args.inputs)
    times = [timestamp(f) for f in files]
    probs, ninl = [], []
    cells_all = {}
    for path, cells, P, n in run(files, args.model, args.jobs):
        probs.append(P)
        ninl.append(n)
        if args.dump_cells and cells is not None:
            cells_all[path] = cells
    if args.dump_cells:
        np.savez_compressed(args.dump_cells, files=np.array(list(cells_all)), cells=np.stack(list(cells_all.values())),
                            probs=np.stack([p for p in probs if p is not None]))
    seq = decode(times, probs)
    with open(args.output, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["timestamp", "file", "value_m3", "status", "raw", "min_digit_conf"])
        last = None
        for f, t, P, v in zip(files, times, probs, seq):
            f = os.path.relpath(f) if os.path.abspath(f).startswith(os.getcwd()) else f
            if P is None:
                w.writerow([t.isoformat(), f, last if last is not None else "", "unreadable", "", ""])
                continue
            raw = raw_reading(P)
            if v is None:
                w.writerow([t.isoformat(), f, last if last is not None else "", "rejected", f"{raw:05d}", f"{P.max(1).min():.2f}"])
            else:
                last = v
                status = "ok" if v == raw else "corrected"
                w.writerow([t.isoformat(), f, v, status, f"{raw:05d}", f"{P.max(1).min():.2f}"])
    print(f"wrote {args.output}", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("-j", "--jobs", type=int, default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("read", help="read single images")
    r.add_argument("images", nargs="+")
    r.set_defaults(fn=cmd_read)
    b = sub.add_parser("batch", help="read a series and decode it as a whole")
    b.add_argument("inputs", nargs="+", help="image files or directories")
    b.add_argument("-o", "--output", default="readings.csv")
    b.add_argument("--dump-cells", help=argparse.SUPPRESS)
    b.set_defaults(fn=cmd_batch)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
