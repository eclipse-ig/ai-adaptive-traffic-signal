"""Frame sources: Raspberry Pi Camera Module (picamera2) or OpenCV fallback.

Both sources run their capture in a background thread and expose only the most
recent frame. Dropping stale frames matters on a Pi 4: inference is slower than
capture, and we always want to detect on what the camera sees *now*.
"""

from __future__ import annotations

import threading
import time

import cv2
import numpy as np

_ROTATIONS = {
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


class FrameSource:
    """Base class holding the latest frame plus the post-capture transforms."""

    def __init__(self, rotate: int = 0, swap_rb: bool = False) -> None:
        self._rotate = rotate
        self._swap_rb = swap_rb
        self._frame: np.ndarray | None = None
        self._seq = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> "FrameSource":
        self._thread = threading.Thread(target=self._loop, name="capture", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._release()

    def _release(self) -> None:  # pragma: no cover - overridden
        pass

    def _loop(self) -> None:  # pragma: no cover - overridden
        raise NotImplementedError

    # -- frame access ------------------------------------------------------
    def _publish(self, frame: np.ndarray) -> None:
        if self._swap_rb:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if self._rotate in _ROTATIONS:
            frame = cv2.rotate(frame, _ROTATIONS[self._rotate])
        with self._lock:
            self._frame = frame
            self._seq += 1

    def read(self) -> tuple[np.ndarray | None, int]:
        """Return (latest_frame, sequence_number). Frame is None until ready."""
        with self._lock:
            return self._frame, self._seq

    def wait_for_frame(self, timeout: float = 10.0) -> bool:
        """Block until the first frame arrives, so startup errors surface early."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._error is not None:
                raise RuntimeError(f"capture failed: {self._error}") from self._error
            if self.read()[0] is not None:
                return True
            time.sleep(0.05)
        return False

    @property
    def error(self) -> BaseException | None:
        return self._error


class PiCameraSource(FrameSource):
    """Camera Module 1/2/3/HQ via picamera2 (libcamera)."""

    def __init__(
        self,
        size: tuple[int, int] = (640, 480),
        fps: int = 30,
        hflip: bool = False,
        vflip: bool = False,
        rotate: int = 0,
        swap_rb: bool = False,
        focus: float | None = None,
    ) -> None:
        super().__init__(rotate=rotate, swap_rb=swap_rb)
        try:
            from libcamera import Transform  # type: ignore
            from picamera2 import Picamera2  # type: ignore
        except ImportError as exc:  # pragma: no cover - Pi-only path
            raise RuntimeError(
                "picamera2 is not importable. On Raspberry Pi OS run:\n"
                "  sudo apt install -y python3-picamera2\n"
                "and create the venv with --system-site-packages so the system "
                "libcamera bindings stay visible.\n"
                "On a non-Pi machine, pass --source 0 or --source clip.mp4 instead."
            ) from exc

        self._picam = Picamera2()
        frame_us = int(1_000_000 / max(1, fps))
        # "RGB888" in libcamera terms yields BGR-ordered bytes in numpy, which is
        # exactly what OpenCV and ultralytics expect. Use --swap-rb if a
        # particular sensor/firmware combo disagrees.
        cfg = self._picam.create_video_configuration(
            main={"size": tuple(size), "format": "RGB888"},
            controls={"FrameDurationLimits": (frame_us, frame_us)},
            buffer_count=4,
            transform=Transform(hflip=int(hflip), vflip=int(vflip)),
        )
        self._picam.configure(cfg)
        self._apply_focus(focus)
        self._picam.start()
        time.sleep(0.5)  # let AE/AWB settle before the first detections

    def _apply_focus(self, focus: float | None) -> None:
        available = getattr(self._picam, "camera_controls", {}) or {}
        if "AfMode" not in available:
            return  # fixed-focus sensor (Camera Module 1/2)
        try:
            if focus is None:
                self._picam.set_controls({"AfMode": 2})  # 2 = Continuous
            else:
                self._picam.set_controls({"AfMode": 0, "LensPosition": float(focus)})
        except Exception as exc:  # pragma: no cover - non-fatal
            print(f"[camera] could not set focus controls: {exc}")

    def _loop(self) -> None:  # pragma: no cover - Pi-only path
        try:
            while not self._stop.is_set():
                self._publish(self._picam.capture_array())
        except BaseException as exc:
            self._error = exc

    def _release(self) -> None:  # pragma: no cover - Pi-only path
        try:
            self._picam.stop()
            self._picam.close()
        except Exception:
            pass


class OpenCVSource(FrameSource):
    """USB webcam (numeric index) or a video file, handy for testing off-Pi."""

    def __init__(
        self,
        source: str,
        size: tuple[int, int] | None = None,
        fps: int = 30,
        rotate: int = 0,
        swap_rb: bool = False,
        loop_file: bool = True,
    ) -> None:
        super().__init__(rotate=rotate, swap_rb=swap_rb)
        self._spec: int | str = int(source) if str(source).isdigit() else source
        self._is_file = isinstance(self._spec, str)
        self._loop_file = loop_file and self._is_file
        self._cap = cv2.VideoCapture(self._spec)
        if not self._cap.isOpened():
            raise RuntimeError(f"could not open source: {source!r}")
        if size and not self._is_file:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
            self._cap.set(cv2.CAP_PROP_FPS, fps)
        native = self._cap.get(cv2.CAP_PROP_FPS) or 0
        self._delay = 1.0 / native if (self._is_file and native > 1) else 0.0

    def _loop(self) -> None:
        try:
            while not self._stop.is_set():
                ok, frame = self._cap.read()
                if not ok:
                    if self._loop_file:
                        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    self._error = self._error or RuntimeError("source ended")
                    break
                self._publish(frame)
                if self._delay:
                    time.sleep(self._delay)
        except BaseException as exc:
            self._error = exc

    def _release(self) -> None:
        try:
            self._cap.release()
        except Exception:
            pass


def open_source(cfg) -> FrameSource:
    """Build the right source for the given AppConfig."""
    if cfg.source is not None:
        src = OpenCVSource(
            cfg.source,
            size=cfg.resolution,
            fps=cfg.fps,
            rotate=cfg.rotate,
            swap_rb=cfg.swap_rb,
        )
    else:
        src = PiCameraSource(
            size=cfg.resolution,
            fps=cfg.fps,
            hflip=cfg.hflip,
            vflip=cfg.vflip,
            rotate=cfg.rotate,
            swap_rb=cfg.swap_rb,
            focus=cfg.focus,
        )
    return src.start()
