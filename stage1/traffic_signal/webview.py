"""One browser page showing the junction, the countdown, north's demand and the
cycle history, plus the camera view when there is one.

Why this exists: with the video in one window and the signal state in a terminal,
you cannot see cause and effect at the same time. Watching "camera saw 4 cars ->
score 4 PCU -> north granted 6 s" in a single view is what makes the system
verifiable rather than merely plausible.

The page itself lives in dashboard.html next to this file. It polls /state four
times a second; everything it shows comes from that one JSON document.

Dependencies are deliberately light: flask, OpenCV and numpy, not torch or
ultralytics. It works with no camera at all (the video panel simply stays
hidden), so `--output web --random` demonstrates the controller on any machine.
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from pathlib import Path
from typing import Callable, Protocol

from .demand import DemandSample
from .statemachine import (APPROACHES, SEQUENCE, SHORT, Colour, Interval,
                           PhaseState, Stage, decide_green)

Box = tuple[int, int, int, int, str, float]   # x1, y1, x2, y2, label, confidence

PAGE = (Path(__file__).with_name("dashboard.html")).read_text(encoding="utf8")

HISTORY_SECONDS = 200      # the chart shows 180 s; keep a little extra
CYCLES_KEPT = 8


class FrameProvider(Protocol):
    """Anything that can hand over the newest frame and its detections."""

    def latest_frame(self) -> tuple[object | None, list[Box]]: ...


def _bgr(hex_colour: str) -> tuple[int, int, int]:
    value = hex_colour.lstrip("#")
    r, g, b = (int(value[i:i + 2], 16) for i in (0, 2, 4))
    return (b, g, r)


# Vehicle classes in fixed palette order (validated for colour-blind safety:
# car, truck, bus pass all-pairs). The same slots as the page and the
# perception overlay, so a car is the same blue everywhere.
CLASS_COLOURS: dict[str, tuple[int, int, int]] = {
    "car": _bgr("#3987e5"),
    "truck": _bgr("#d95926"),
    "bus": _bgr("#199e70"),
    "motorcycle": _bgr("#c98500"),
    "bicycle": _bgr("#d55181"),
    "train": _bgr("#0ca30c"),
}
DEFAULT_COLOUR = _bgr("#898781")
# label ink inside a coloured box: white, except near-black on yellow
DARK_INK_CLASSES = {"motorcycle"}

LAMP_BGR = {
    Colour.RED: _bgr("#d03b3b"),
    Colour.AMBER: _bgr("#fab219"),
    Colour.GREEN: _bgr("#0ca30c"),
}
LAMP_DARK = {colour: tuple(int(c * 0.22) for c in bgr)
             for colour, bgr in LAMP_BGR.items()}


class SignalBroker:
    """Holds the newest annotated frame and state, and serves them to clients."""

    def __init__(self, jpeg_quality: int = 70) -> None:
        self._cond = threading.Condition()
        self._jpeg: bytes | None = None
        self._seq = 0
        self._state: dict = {"interval": None, "active": None,
                             "aspects": {a: "RED" for a in APPROACHES},
                             "known": False, "counts": {}}
        self._clients = 0
        self._clients_lock = threading.Lock()   # one server thread per viewer
        self.quality = int(jpeg_quality)

    @property
    def has_clients(self) -> bool:
        return self._clients > 0

    def publish(self, jpeg: bytes | None, state: dict) -> None:
        with self._cond:
            self._state = state
            if jpeg is not None:
                self._jpeg = jpeg
                self._seq += 1
                self._cond.notify_all()

    def state(self) -> dict:
        with self._cond:
            return dict(self._state)

    def frames(self):
        with self._clients_lock:
            self._clients += 1
        try:
            last = -1
            while True:
                with self._cond:
                    if self._seq == last:
                        self._cond.wait(5.0)
                    jpeg, seq = self._jpeg, self._seq
                if jpeg is None or seq == last:
                    continue
                last = seq
                yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                       + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
        finally:
            with self._clients_lock:
                self._clients = max(0, self._clients - 1)


def start_server(broker: SignalBroker, host: str, port: int):
    """Bind now, serve in a daemon thread.

    Binding in the caller's thread means "port already in use" raises OSError
    here, where run.py reports it; `app.run()` in a thread would only print a
    traceback from that thread while the controller carried on without a page.
    """
    from flask import Flask, Response, jsonify
    from werkzeug.serving import make_server

    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    app = Flask(__name__)

    @app.get("/")
    def index():
        return Response(PAGE, mimetype="text/html")

    @app.get("/video")
    def video():
        return Response(broker.frames(),
                        mimetype="multipart/x-mixed-replace; boundary=frame",
                        headers={"Cache-Control": "no-store", "Pragma": "no-cache"})

    @app.get("/state")
    def state():
        return jsonify(broker.state())

    server = make_server(host, port, app, threaded=True)
    threading.Thread(target=server.serve_forever, name="signal-web",
                     daemon=True).start()
    return server


class WebOutput:
    """Publishes the signal state, its recent history, and the camera view."""

    def __init__(self, config, frame_provider: FrameProvider | None = None,
                 host: str = "0.0.0.0", port: int = 8080,
                 publish_hz: float = 8.0, jpeg_quality: int = 70,
                 size: tuple[int, int] = (640, 480), source_label: str = "",
                 status_provider: Callable[[], dict] | None = None) -> None:
        try:
            import cv2  # noqa: F401
            import numpy  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "the web view needs OpenCV and numpy.\n"
                "Activate the project venv, or use --output console/gpio/esp32."
            ) from exc

        self.config = config
        self._provider = frame_provider
        self._status = status_provider
        self._source_label = source_label
        self._interval = 1.0 / publish_hz if publish_hz > 0 else 0.0
        self._next = 0.0
        self._size = size
        self._broker = SignalBroker(jpeg_quality)
        try:
            self._server = start_server(self._broker, host, port)
        except ImportError as exc:
            raise RuntimeError(
                f"the web view needs flask: {exc}\n"
                "Install it with 'pip install flask', or use --output console/gpio/esp32."
            ) from exc
        self.host, self.port = host, port
        self._formula = "  ·  ".join(config.summary()[2:4])

        # history, kept here so the page can be opened mid-run and still
        # show the last few minutes
        self._t0: float | None = None
        self._history: deque[tuple[float, float | None]] = deque(maxlen=HISTORY_SECONDS)
        self._next_sample = 0.0
        self._cycles: deque[dict] = deque(maxlen=CYCLES_KEPT)
        self._last_interval: Interval | None = None
        self._plan_north: float | None = config.min_green

    # -- bookkeeping -------------------------------------------------------
    def _record(self, state: PhaseState, demand: DemandSample, now: float) -> None:
        if self._t0 is None:
            self._t0 = now
        t = round(now - self._t0, 1)
        if now >= self._next_sample:
            self._next_sample = now + 1.0
            self._history.append((t, round(demand.score, 2) if demand.known else None))

        if state.interval is self._last_interval:
            return
        self._last_interval = state.interval
        score = round(demand.score, 2) if demand.known else None
        if state.interval is Interval.N_GREEN and state.granted_green is not None:
            raw = (decide_green(self.config, demand.score).raw
                   if demand.known else state.granted_green)
            self._cycles.appendleft({
                "cycle": state.cycle, "t": t, "score": score,
                "green": round(state.granted_green, 2), "raw": round(raw, 2),
                "kind": state.grant_kind or "adaptive"})
            self._plan_north = state.granted_green
        elif state.interval is Interval.E_GREEN and state.grant_kind == "skipped":
            self._cycles.appendleft({
                "cycle": state.cycle, "t": t, "score": score, "green": 0.0,
                "raw": 0.0, "kind": "skipped"})
            self._plan_north = None

    def _plan(self) -> list[dict]:
        """This cycle's intervals and durations, for the timeline."""
        cfg = self.config
        plan = []
        for interval in SEQUENCE:
            if interval.approach == "north" and self._plan_north is None:
                dur = 0.0                  # north skipped this cycle
            elif interval is Interval.N_GREEN:
                dur = self._plan_north
            elif interval.stage is Stage.AMBER:
                dur = cfg.amber
            elif interval.stage is Stage.ALL_RED:
                dur = cfg.all_red
            else:
                dur = cfg.fixed_green_for(interval.approach)
            plan.append({"name": interval.value, "approach": interval.approach,
                         "stage": interval.stage.value, "dur": round(dur, 2)})
        return plan

    # -- drawing -----------------------------------------------------------
    def _placeholder(self):
        import cv2
        import numpy as np

        canvas = np.full((self._size[1], self._size[0], 3), 22, dtype="uint8")
        cv2.putText(canvas, "no camera", (24, 44), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (110, 110, 110), 2, cv2.LINE_AA)
        return canvas

    def _draw(self, frame, boxes: list[Box], state: PhaseState,
              demand: DemandSample):
        import cv2

        canvas = frame.copy() if frame is not None else self._placeholder()
        height, width = canvas.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX

        for x1, y1, x2, y2, label, conf in boxes:
            colour = CLASS_COLOURS.get(label.lower(), DEFAULT_COLOUR)
            ink = (20, 20, 20) if label.lower() in DARK_INK_CLASSES else (255, 255, 255)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), colour, 2)
            text = f"{label} {conf:.0%}"
            (tw, th), _ = cv2.getTextSize(text, font, 0.45, 1)
            box_w, box_h = tw + 8, th + 8
            # keep the label inside the frame on every side
            left = max(0, min(x1, width - box_w))
            top = y1 - box_h if y1 - box_h >= 0 else min(y1, height - box_h)
            cv2.rectangle(canvas, (left, top), (left + box_w, top + box_h), colour, -1)
            cv2.putText(canvas, text, (left + 4, top + th + 3), font, 0.45, ink, 1,
                        cv2.LINE_AA)

        self._draw_heads(canvas, state, demand)
        return canvas

    def _draw_heads(self, canvas, state: PhaseState, demand: DemandSample) -> None:
        """Four compact signal heads burned into the frame, so the aspect is
        visible in the raw stream and any recording of it, not only on the page."""
        import cv2
        import numpy as np

        pad, radius, gap, col_gap = 7, 8, 5, 10
        head_w = 2 * radius
        label_h = 16
        box_w = 2 * pad + 4 * head_w + 3 * col_gap
        box_h = 2 * pad + 6 * radius + 2 * gap + label_h
        h, w = canvas.shape[:2]
        x0, y0 = w - box_w - 12, 12

        panel = canvas[y0:y0 + box_h, x0:x0 + box_w]
        if panel.size:
            cv2.addWeighted(np.zeros_like(panel), 0.62, panel, 0.38, 0, panel)

        for column, approach in enumerate(APPROACHES):
            cx = x0 + pad + radius + column * (head_w + col_gap)
            shown = state.aspects[approach]
            for index, colour in enumerate((Colour.RED, Colour.AMBER, Colour.GREEN)):
                cy = y0 + pad + radius + index * (2 * radius + gap)
                cv2.circle(canvas, (cx, cy), radius,
                           LAMP_BGR[colour] if shown is colour else LAMP_DARK[colour], -1)
            letter = SHORT[approach]
            (tw, _), _ = cv2.getTextSize(letter, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
            cv2.putText(canvas, letter, (cx - tw // 2, y0 + box_h - pad),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (240, 240, 240) if approach == state.active
                        else (140, 140, 140), 1, cv2.LINE_AA)

        lines = [f"{state.remaining:4.1f}s", state.interval.value.replace("_", " ")]
        if demand.known:
            lines.append(f"N: S={demand.score:.1f} PCU")
        right = x0 + box_w
        text_y = y0 + box_h + 18
        for line in lines:
            (tw, _), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
            tx = max(4, right - tw)
            cv2.putText(canvas, line, (tx, text_y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.44, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(canvas, line, (tx, text_y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.44, (240, 240, 240), 1, cv2.LINE_AA)
            text_y += 17

    # -- SignalOutput ------------------------------------------------------
    def apply(self, state: PhaseState, demand: DemandSample, now: float) -> None:
        from .outputs import assert_safe

        assert_safe(state)
        # Bookkeeping runs every tick so no transition is missed; only the
        # publishing below is rate-limited.
        self._record(state, demand, now)
        if self._interval and now < self._next:
            return
        self._next = now + self._interval

        payload = {
            "interval": state.interval.value,
            "aspects": {a: state.aspects[a].value for a in APPROACHES},
            "active": state.active,
            "remaining": round(state.remaining, 2),
            "duration": round(state.duration, 2),
            "cycle": state.cycle,
            "granted_green": (round(state.granted_green, 2)
                              if state.granted_green is not None else None),
            "oversaturated": state.oversaturated,
            "reason": state.reason or (demand.reason if not demand.known else ""),
            "known": demand.known,
            "score": round(demand.score, 2) if demand.known else None,
            "band": demand.band,
            "counts": {k: (int(v) if float(v).is_integer() else round(float(v), 1))
                       for k, v in demand.counts.items()},
            "capacity_fraction": (round(demand.capacity_fraction, 3)
                                  if demand.capacity_fraction is not None else 0.0),
            "lane_capacity": self.config.lane_capacity,
            "min_green": round(self.config.min_green, 2),
            "all_red": round(self.config.all_red, 2),
            "max_green": round(self.config.max_green, 2),
            "mode": self.config.mode,
            "formula": self._formula,
            "source": self._source_label,
            "uptime": round(now - self._t0, 1) if self._t0 is not None else 0.0,
            "history": list(self._history),
            "cycles": list(self._cycles),
            "plan": self._plan(),
            "plan_index": SEQUENCE.index(state.interval),
            "has_video": self._provider is not None,
            "detect_fps": None,
            "status": {},
        }
        if self._status is not None:
            try:
                payload["status"] = dict(self._status())
            except Exception:
                payload["status"] = {}

        jpeg = None
        fps = getattr(self._provider, "detect_fps", None) if self._provider else None
        if fps:
            payload["detect_fps"] = round(float(fps), 2)
        if self._provider is not None and self._broker.has_clients:
            import cv2

            frame, boxes = self._provider.latest_frame()
            canvas = self._draw(frame, boxes, state, demand)
            ok, buffer = cv2.imencode(".jpg", canvas,
                                      [int(cv2.IMWRITE_JPEG_QUALITY),
                                       self._broker.quality])
            if ok:
                jpeg = buffer.tobytes()

        self._broker.publish(jpeg, payload)

    def note(self, text: str) -> None:
        """Console territory; the page shows state rather than a log."""

    def close(self) -> None:
        self._broker.publish(None, {**self._broker.state(), "interval": None})
        server = getattr(self, "_server", None)
        if server is not None:
            threading.Thread(target=server.shutdown, daemon=True).start()
