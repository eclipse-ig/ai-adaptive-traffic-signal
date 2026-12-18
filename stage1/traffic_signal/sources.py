"""Where vehicle counts come from.

Stage 1 ships three sources that need no camera. `DetectorSource` arrives in
stage 4 and will implement the same methods, so nothing in the controller changes.

Two conventions worth knowing:

* A source emits at a steady rate whether or not the numbers changed. The demand
  estimator's staleness check exists to notice a *dead* source, so one that stays
  quiet because nothing moved would be wrongly treated as failed.
* Sources never print. They queue messages, which the run loop drains and hands to
  the output, so nothing corrupts the live countdown line.
"""

from __future__ import annotations

import random
import re
import sys
import threading
import time
from pathlib import Path
from typing import Mapping, Protocol, Sequence

# stage1/traffic_signal/sources.py -> stage1 -> project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# "car=4, truck=1" / "car 4" / "car: 4", one or many per line
_ENTRY = re.compile(r"([A-Za-z_][\w-]*)\s*[:= ]\s*(\d+)")

DEFAULT_FILE_CONTENTS = """\
# Vehicle counts for the monitored approach. Edit and save while the
# controller runs; changes take effect within the smoothing window.
#
# Format:  name=count, separated by commas or newlines.
# An empty list (or all zeros) means the approach is empty and the
# phase will be skipped.

car=4, truck=1
"""


class DemandSource(Protocol):
    def poll(self, now: float) -> Mapping[str, int] | None: ...
    def resample(self) -> None: ...
    def take_messages(self) -> list[str]: ...
    def close(self) -> None: ...


def parse_counts(text: str) -> dict[str, int]:
    """Parse a liberal 'car=4, truck=1' format, ignoring blanks and # comments."""
    counts: dict[str, int] = {}
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        for name, value in _ENTRY.findall(line):
            counts[name.lower()] = counts.get(name.lower(), 0) + int(value)
    return counts


def describe(counts: Mapping[str, int]) -> str:
    return ", ".join(f"{k}={v}" for k, v in sorted(counts.items()) if v) or "empty"


class _BaseSource:
    """Shared rate limiting and message queueing."""

    def __init__(self, emit_hz: float = 5.0) -> None:
        self._interval = 1.0 / emit_hz if emit_hz > 0 else 0.0
        self._next = 0.0
        self._messages: list[str] = []
        # DetectorSource queues messages from its own thread
        self._messages_lock = threading.Lock()

    def _due(self, now: float) -> bool:
        if now < self._next:
            return False
        self._next = now + self._interval
        return True

    def _say(self, text: str) -> None:
        with self._messages_lock:
            self._messages.append(text)

    def take_messages(self) -> list[str]:
        with self._messages_lock:
            pending, self._messages = self._messages, []
        return pending

    def resample(self) -> None:
        """Called at each cycle boundary. Only RandomSource cares."""

    def close(self) -> None:
        pass


class StaticSource(_BaseSource):
    """Fixed counts, for a quick run with no file involved."""

    def __init__(self, counts: Mapping[str, int], emit_hz: float = 5.0) -> None:
        super().__init__(emit_hz)
        self._counts = dict(counts)

    def poll(self, now: float) -> Mapping[str, int] | None:
        if not self._due(now):
            return None
        return dict(self._counts)


class ManualSource(_BaseSource):
    """Reads counts from a text file you can edit while the controller runs.

    This is what lets the whole controller be finished and demonstrated before
    detection is reliable. Re-reads the file only when its mtime or size changes.
    """

    def __init__(self, path: str | Path, emit_hz: float = 5.0,
                 create_if_missing: bool = True) -> None:
        super().__init__(emit_hz)
        self.path = Path(path)
        self._counts: dict[str, int] = {}
        self._signature: tuple[float, int] | None = None
        self._warned_missing = False

        if create_if_missing and not self.path.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(DEFAULT_FILE_CONTENTS, encoding="utf8")
            self._say(f"created {self.path} with example counts")

        self._reload()

    def poll(self, now: float) -> Mapping[str, int] | None:
        if not self._due(now):
            return None
        self._reload()
        return dict(self._counts)

    def _reload(self) -> None:
        try:
            stat = self.path.stat()
        except OSError:
            if not self._warned_missing:
                self._warned_missing = True
                self._say(f"{self.path} is missing, treating the approach as empty")
            self._counts = {}
            self._signature = None
            return

        self._warned_missing = False
        signature = (stat.st_mtime, stat.st_size)
        if signature == self._signature:
            return
        self._signature = signature

        try:
            text = self.path.read_text(encoding="utf8")
        except OSError as exc:          # mid-write on some editors
            self._say(f"could not read {self.path}: {exc}")
            return

        new_counts = parse_counts(text)
        if new_counts != self._counts:
            self._say(f"counts changed -> {describe(new_counts)}")
        self._counts = new_counts


class RandomSource(_BaseSource):
    """Fresh random counts once per cycle, to exercise the whole score range.

    The draw happens on `resample()`, which the run loop calls when the cross
    street goes green. That is deliberate: the new value then has the cross green,
    amber and clearance intervals to fill the smoothing window before the next
    grant, so the score shown on screen always matches the green that was awarded.
    Re-drawing at the grant itself would leave the display disagreeing with the
    countdown.
    """

    DEFAULT_MIX = {"car": 7, "truck": 2, "bus": 1}
    _FILL_ATTEMPTS = 6      # consecutive misfits before the lane counts as full

    def __init__(self, weights: Mapping[str, float],
                 mix: Mapping[str, int] | None = None,
                 max_pcu: float = 10.0, emit_hz: float = 5.0,
                 seed: int | None = None) -> None:
        super().__init__(emit_hz)
        mix = dict(mix) if mix else dict(self.DEFAULT_MIX)
        if not mix:
            raise ValueError("RandomSource needs at least one class")
        if any(v <= 0 for v in mix.values()):
            raise ValueError("mix frequencies must be > 0")
        if max_pcu < 0:
            raise ValueError("max_pcu must be >= 0")

        self._classes = tuple(mix)
        self._frequencies = tuple(float(mix[name]) for name in self._classes)
        self._weights = {name: float(weights.get(name, 1.0))
                         for name in self._classes}
        if any(w <= 0 for w in self._weights.values()):
            raise ValueError("PCU weights for random classes must be > 0")
        self._max_pcu = max_pcu
        self._rng = random.Random(seed)
        self._counts: dict[str, int] = {}
        self.resample()

    def resample(self) -> None:
        """Draw a queue by filling a random PCU budget.

        Drawing a *vehicle count* would be wrong: eight vehicles that might each
        be a 3-PCU bus implies 24 PCU crammed into an 8-PCU lane. Budgeting in PCU
        keeps the queue physically plausible and puts the resulting score where it
        is useful — spread across the adaptive range, empty now and then, and
        occasionally beyond capacity so oversaturation gets exercised.
        """
        target = self._rng.uniform(0.0, self._max_pcu)
        counts: dict[str, int] = {}
        total = 0.0
        misses = 0
        while misses < self._FILL_ATTEMPTS:
            name = self._rng.choices(self._classes, weights=self._frequencies,
                                     k=1)[0]
            weight = self._weights[name]
            if total + weight <= target:
                counts[name] = counts.get(name, 0) + 1
                total += weight
                misses = 0
            else:
                misses += 1

        self._counts = counts
        self._say(f"random demand for next cycle -> {describe(counts)} "
                  f"({total:.1f} PCU)")

    def poll(self, now: float) -> Mapping[str, int] | None:
        if not self._due(now):
            return None
        return dict(self._counts)


class DetectorSource(_BaseSource):
    """Real demand: the camera through YOLO, as a DemandSource.

    This is the bridge that makes the project what it claims to be — detections
    drive the signal timing. The controller is unchanged; it just receives counts
    from a camera instead of a file.

    Design notes:

    * `vehicle_counter` (and therefore torch, ultralytics and OpenCV) is imported
      **here, not at module level**, so the rest of stage 1 keeps running on a bare
      Raspberry Pi OS Python with no venv and no pip installs.
    * No tracker. Demand is an instantaneous count of what is queued, and
      `DemandEstimator` already smooths it with a rolling median. Tracking would
      only be needed for per-vehicle waiting time.
    * Detection sets its own pace, so there is no rate limiter here: one
      observation is emitted per completed inference, which is exactly what the
      median window wants.
    * A failing camera does **not** raise. `poll()` returns None, the estimator
      goes stale and reports UNKNOWN, and the controller grants minimum green.
      Failing safe matters more than failing loudly for a signal.
    * A failed inference is retried rather than ending detection for good, so
      one bad frame or a transient error does not pin north to minimum green
      for the rest of the run. Only a long unbroken run of failures gives up.
    """

    _STATS_EVERY = 15.0     # seconds between throughput reports
    _RETRY_DELAY = 1.0      # seconds between attempts after a failed inference
    _MAX_FAILURES = 30      # consecutive failures before detection gives up

    def __init__(self, model: str | None = None, imgsz: int = 320,
                 conf: float | None = None, classes: Sequence[str] | None = None,
                 video: str | None = None, size: tuple[int, int] = (640, 480),
                 fps: int = 30, rotate: int = 0, focus: float | None = None,
                 max_det: int = 50, warmup: bool = True) -> None:
        super().__init__(emit_hz=0.0)      # the detector is the rate limiter

        if str(PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT))
        try:
            from vehicle_counter.camera import open_source
            from vehicle_counter.config import (DEFAULT_CLASSES, DEFAULT_CONF,
                                                DEFAULT_MODEL, AppConfig)
            from vehicle_counter.detector import VehicleDetector
        except ImportError as exc:
            raise RuntimeError(
                "the camera pipeline is not importable, so --detector cannot run.\n"
                f"Expected the vehicle_counter package under {PROJECT_ROOT}.\n"
                "It needs the project venv:\n"
                "  source venv/bin/activate\n"
                "and if that fails, run ./setup.sh first.\n"
                "Without a camera, use --random or --counts instead."
            ) from exc

        wanted = tuple(classes) if classes is not None else DEFAULT_CLASSES
        if "all" in wanted:
            wanted = ()

        app = AppConfig(
            model=model or DEFAULT_MODEL,
            imgsz=imgsz,
            conf=DEFAULT_CONF if conf is None else conf,
            classes=wanted,
            max_det=max_det,
            width=size[0],
            height=size[1],
            fps=fps,
            rotate=rotate,
            focus=focus,
            source=video,
        )

        self.error: BaseException | None = None
        self._detector = VehicleDetector(
            model=app.model, imgsz=app.imgsz, conf=app.conf, iou=app.iou,
            classes=app.classes, max_det=app.max_det,
        )
        self._say(f"model {self._detector.path} ({self._detector.backend}) "
                  f"imgsz={app.imgsz} conf={app.conf}")
        if self._detector.backend != "NCNN":
            self._say(f"WARNING: {self._detector.backend} backend is 5-10x slower "
                      f"than NCNN on a Pi. Run ./setup.sh to build the fast model.")
        self._say(f"counting: {', '.join(self._detector.class_labels)}")

        if warmup:
            self._detector.warmup((app.width, app.height))

        self._frames = open_source(app)
        if not self._frames.wait_for_frame(timeout=15.0):
            self._frames.stop()
            raise RuntimeError(
                "no frames arrived within 15s. For the Pi camera check the ribbon "
                "cable and try `rpicam-hello`; for a video file check the path.")
        first, _ = self._frames.read()
        self._say(f"capturing {first.shape[1]}x{first.shape[0]} from "
                  f"{video or 'the Pi camera'}")

        self._counts: dict[str, int] = {}
        self._seq = 0
        self._last_polled = -1
        self._detect_fps = 0.0
        self._frame = None
        self._boxes: list[tuple[int, int, int, int, str, float]] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._reported_capture_error = False
        self._thread = threading.Thread(target=self._loop, name="detect",
                                        daemon=True)
        self._thread.start()

    # -- detection thread --------------------------------------------------
    def _loop(self) -> None:
        last_frame = -1
        ema = 0.0
        failures = 0
        next_stats = time.monotonic() + self._STATS_EVERY
        while not self._stop.is_set():
            frame, seq = self._frames.read()
            if frame is None or seq == last_frame:
                time.sleep(0.005)
                continue
            last_frame = seq

            started = time.perf_counter()
            try:
                detections = self._detector.detect(frame)
            except Exception as exc:          # keep the signal running
                self.error = exc
                failures += 1
                if failures == 1:
                    self._say(f"detection failed ({exc}); north falls back to "
                              f"minimum green while it retries")
                if failures >= self._MAX_FAILURES:
                    self._say(f"detection failed {failures} times in a row, "
                              f"giving up; north stays on minimum green")
                    return
                self._stop.wait(self._RETRY_DELAY)
                continue
            if failures:
                self._say(f"detection recovered after {failures} failure(s)")
                failures = 0
                self.error = None
            elapsed = time.perf_counter() - started

            instant = 1.0 / elapsed if elapsed > 0 else 0.0
            ema = instant if ema == 0 else 0.8 * ema + 0.2 * instant

            counts: dict[str, int] = {}
            boxes = []
            for detection in detections:
                counts[detection.label] = counts.get(detection.label, 0) + 1
                # Plain tuples, not Detection objects, so the web view can draw
                # them without importing anything from vehicle_counter.
                boxes.append((detection.x1, detection.y1, detection.x2,
                              detection.y2, detection.label, detection.conf))

            with self._lock:
                self._counts = counts
                self._boxes = boxes
                self._frame = frame
                self._seq += 1
                self._detect_fps = ema

            if time.monotonic() >= next_stats:
                next_stats = time.monotonic() + self._STATS_EVERY
                self._say(f"detector {ema:.1f} FPS, currently seeing "
                          f"{describe(counts)}")

    # -- DemandSource ------------------------------------------------------
    def poll(self, now: float) -> Mapping[str, int] | None:
        capture_error = self._frames.error
        if capture_error is not None and not self._reported_capture_error:
            self._reported_capture_error = True
            self.error = capture_error
            self._say(f"capture stopped, falling back to minimum green: "
                      f"{capture_error}")

        with self._lock:
            if self._seq == self._last_polled:
                return None          # nothing new since the last inference
            self._last_polled = self._seq
            return dict(self._counts)

    @property
    def detect_fps(self) -> float:
        with self._lock:
            return self._detect_fps

    def latest_frame(self):
        """Newest inferred frame and its boxes, for the web view.

        Returns a copy: the caller draws on it, and the detection thread must not
        find it mutated underneath.
        """
        with self._lock:
            frame = None if self._frame is None else self._frame.copy()
            return frame, list(self._boxes)

    def close(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._frames.stop()
