"""watercam: read water meters from ESP32-CAM snapshots.

    python -m watercam serve                    # run: web UI + MQTT (default in Docker)
    python -m watercam once main [--debug x.jpg] # read one frame
    python -m watercam setup main --rotate -30.5 # grab a reference image
    python -m watercam set main 473              # correct the tracked whole m³

Config: $WATERCAM_CONFIG (default /config/watercam.toml)
Data:   $WATERCAM_DATA   (default /data)
Pictures: $WATERCAM_PICTURES, one per day and meter (default: none are kept)
MQTT password may come from $WATERCAM_MQTT_PASSWORD.
"""

import argparse
import logging
import os
import signal
import sys
import time
import tomllib

import cv2

from .reader import Meter, annotate, fetch


def load_config(path):
    with open(path, "rb") as fh:
        cfg = tomllib.load(fh)
    if not cfg.get("meters"):
        raise SystemExit(f"{path}: no [meters.<name>] section")
    mqtt = cfg.setdefault("mqtt", {})
    if os.environ.get("WATERCAM_MQTT_PASSWORD"):
        mqtt["password"] = os.environ["WATERCAM_MQTT_PASSWORD"]
    return cfg


def cmd_serve(args, cfg):
    from . import web
    from .mqtt import MqttBridge
    from .service import MeterWorker

    # One frame per second and meter: spreading that over all cores costs far
    # more CPU than it saves time (OpenBLAS: OPENBLAS_NUM_THREADS in the environment).
    cv2.setNumThreads(1)

    config_dir = os.path.dirname(os.path.abspath(args.config))
    bridge = None
    workers = []

    def on_update(worker):
        if bridge is not None:
            bridge.publish(worker)

    for name, mcfg in cfg["meters"].items():
        workers.append(MeterWorker(name, mcfg, config_dir, args.data, on_update,
                                   os.environ.get("WATERCAM_PICTURES")))
    if cfg["mqtt"].get("enabled", True) and cfg["mqtt"].get("host"):
        bridge = MqttBridge(cfg["mqtt"], workers)
        bridge.start()
    webcfg = cfg.get("web", {})
    web.start(workers, bridge, webcfg.get("host", "0.0.0.0"), int(webcfg.get("port", 8080)))
    for w in workers:
        w.start()

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    while True:
        time.sleep(3600)


def _meter(args, cfg):
    if args.meter not in cfg["meters"]:
        raise SystemExit(f"unknown meter {args.meter}; configured: {', '.join(cfg['meters'])}")
    return Meter(args.meter, cfg["meters"][args.meter], os.path.dirname(os.path.abspath(args.config)), args.data)


def cmd_once(args, cfg):
    m = _meter(args, cfg)
    now = time.time()
    res = m.update(m.analyse(fetch(m.url)), now)
    if res is None:
        print("frame not usable (alignment failed / needle not found)")
    elif not res["ok"]:
        print(f"skipped: {res['reason']}")
    else:
        print(f"{res['value']:.4f} m³  dials {' '.join(f'{v:.2f}' for v in res['dials'])}")
    if args.debug and res is not None:
        cv2.imwrite(args.debug, annotate(m, res) if res.get("ok") else res["warped"])


def cmd_setup(args, cfg):
    mcfg = cfg["meters"][args.meter]
    img = fetch(mcfg["url"])
    if args.rotate:
        h, w = img.shape[:2]
        img = cv2.warpAffine(img, cv2.getRotationMatrix2D((w / 2, h / 2), args.rotate, 1), (w, h))
    path = os.path.join(os.path.dirname(os.path.abspath(args.config)), mcfg["reference"])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, img)
    print(f"saved {path}; now set dial centres and drum positions in the config")


def cmd_set(args, cfg):
    m = _meter(args, cfg)
    m.set_integer(args.value)
    print(f"{args.meter}: whole m³ set to {args.value} (restart the service if it is running)")


def main():
    ap = argparse.ArgumentParser(prog="watercam", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.environ.get("WATERCAM_CONFIG", "/config/watercam.toml"))
    ap.add_argument("--data", default=os.environ.get("WATERCAM_DATA", "/data"))
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("serve", help="run web UI + MQTT (default)")
    o = sub.add_parser("once", help="read one frame")
    o.add_argument("meter")
    o.add_argument("--debug", help="write annotated image here")
    s = sub.add_parser("setup", help="grab a frame as reference image")
    s.add_argument("meter")
    s.add_argument("--rotate", type=float, default=0.0, help="degrees (counter-clockwise) to make the drums horizontal")
    c = sub.add_parser("set", help="correct the tracked whole m³")
    c.add_argument("meter")
    c.add_argument("value", type=int)
    args = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    {"serve": cmd_serve, None: cmd_serve, "once": cmd_once, "setup": cmd_setup, "set": cmd_set}[args.cmd](args, cfg)


if __name__ == "__main__":
    main()
