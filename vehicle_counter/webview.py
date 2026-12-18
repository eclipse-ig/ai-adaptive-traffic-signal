"""MJPEG web view.

Why a browser view rather than only an OpenCV window: Raspberry Pi Connect
screen sharing repaints the whole desktop, so a local cv2 window feels sluggish
over the internet. Serving MJPEG lets you watch from any browser on the network
(or from the Pi's own browser inside a Connect session) at far lower overhead.
"""

from __future__ import annotations

import logging
import threading
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

PAGE = (Path(__file__).with_name("page.html")).read_text(encoding="utf8")


class StreamBroker:
    """Holds the newest annotated frame plus stats, and hands them to clients."""

    def __init__(self, jpeg_quality: int = 70) -> None:
        self._cond = threading.Condition()
        self._jpeg: bytes | None = None
        self._seq = 0
        self._stats: dict = {
            "counts": {}, "total_now": 0, "total_seen": None,
            "detect_fps": None, "camera_fps": None,
        }
        self._clients = 0
        self._clients_lock = threading.Lock()   # one thread per viewer
        self._quality = int(jpeg_quality)

    @property
    def has_clients(self) -> bool:
        return self._clients > 0

    def publish(self, frame: np.ndarray, stats: dict) -> None:
        # Only pay the JPEG encode cost when somebody is actually watching.
        encoded: bytes | None = None
        if self._clients > 0:
            ok, buf = cv2.imencode(
                ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), self._quality]
            )
            if ok:
                encoded = buf.tobytes()
        with self._cond:
            self._stats = stats
            if encoded is not None:
                self._jpeg = encoded
                self._seq += 1
                self._cond.notify_all()

    def stats(self) -> dict:
        with self._cond:
            return dict(self._stats)

    def _next_frame(self, last_seq: int, timeout: float = 5.0):
        with self._cond:
            if self._seq == last_seq:
                self._cond.wait(timeout)
            return self._jpeg, self._seq

    def frames(self):
        """Generator of multipart JPEG chunks for one client."""
        with self._clients_lock:
            self._clients += 1
        try:
            last = -1
            while True:
                jpeg, seq = self._next_frame(last)
                if jpeg is None or seq == last:
                    continue  # nothing new yet, keep the connection alive
                last = seq
                yield (
                    b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                    + str(len(jpeg)).encode()
                    + b"\r\n\r\n"
                    + jpeg
                    + b"\r\n"
                )
        finally:
            with self._clients_lock:
                self._clients = max(0, self._clients - 1)


def make_stats(
    counts: Counter[str],
    cumulative: Counter[str] | None,
    camera_fps: float | None,
    detect_fps: float | None,
) -> dict:
    return {
        "counts": dict(counts),
        "total_now": int(sum(counts.values())),
        "total_seen": int(sum(cumulative.values())) if cumulative is not None else None,
        "by_type_seen": dict(cumulative) if cumulative is not None else None,
        "camera_fps": round(camera_fps, 1) if camera_fps else None,
        "detect_fps": round(detect_fps, 2) if detect_fps else None,
    }


def serve_in_background(app, host: str, port: int, name: str):
    """Bind now, serve in a daemon thread.

    Binding happens here, in the caller's thread, so "port already in use"
    raises OSError immediately where it can be handled. `app.run()` inside a
    thread would only print a traceback from that thread while the program
    carried on without a web view.
    """
    from werkzeug.serving import make_server

    server = make_server(host, port, app, threaded=True)
    thread = threading.Thread(target=server.serve_forever, name=name, daemon=True)
    thread.start()
    return server


def start_server(broker: StreamBroker, host: str = "0.0.0.0", port: int = 8000):
    """Run Flask in a daemon thread and return the app.

    Raises OSError if the port cannot be bound (e.g. already in use).
    """
    from flask import Flask, Response, jsonify

    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    app = Flask(__name__)

    @app.get("/")
    def index():
        return Response(PAGE, mimetype="text/html")

    @app.get("/video")
    def video():
        return Response(
            broker.frames(),
            mimetype="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate",
                     "Pragma": "no-cache"},
        )

    @app.get("/stats")
    def stats():
        return jsonify(broker.stats())

    serve_in_background(app, host, port, "webserver")
    return app
