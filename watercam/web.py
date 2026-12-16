"""Small HTTP server: status page, JSON API and the latest images."""

import json
import logging
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

log = logging.getLogger(__name__)

STATIC = os.path.join(os.path.dirname(__file__), "static")


def make_handler(workers, mqtt_bridge):
    by_name = {w.meter.name: w for w in workers}

    class Handler(BaseHTTPRequestHandler):
        server_version = "watercam"

        def log_message(self, fmt, *args):  # keep the container log quiet
            log.debug("%s " + fmt, self.address_string(), *args)

        def _send(self, code, body, ctype, cache=False):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            if not cache:
                self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self):
            path = urlsplit(self.path).path.rstrip("/") or "/"
            parts = path.strip("/").split("/")
            if path == "/":
                with open(os.path.join(STATIC, "index.html"), "rb") as fh:
                    return self._send(200, fh.read(), "text/html; charset=utf-8")
            if path == "/api/status":
                return self._json({
                    "mqtt": {"enabled": mqtt_bridge is not None,
                             "connected": bool(mqtt_bridge and mqtt_bridge.connected)},
                    "meters": [w.snapshot() for w in workers],
                })
            if len(parts) == 3 and parts[0] == "api" and parts[1] in by_name:
                w = by_name[parts[1]]
                if parts[2] in ("image.jpg", "raw.jpg"):
                    img = w.image("raw" if parts[2] == "raw.jpg" else "annotated")
                    if img is None:
                        return self._send(404, b"no image yet", "text/plain")
                    return self._send(200, img, "image/jpeg")
                if parts[2] == "history":
                    return self._json([[round(t), round(v, 4)] for t, v in w.history_points()])
            if path == "/healthz":
                ok = all(w.camera_online() for w in workers)
                return self._send(200 if ok else 503, b"ok" if ok else b"camera offline", "text/plain")
            self._send(404, b"not found", "text/plain")

    return Handler


def start(workers, mqtt_bridge, host="0.0.0.0", port=8080):
    srv = ThreadingHTTPServer((host, port), make_handler(workers, mqtt_bridge))
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, name="web", daemon=True).start()
    log.info("web UI on http://%s:%d/", host, port)
    return srv
