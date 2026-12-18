"""Entry point: capture -> detect -> count -> display.

Pipeline shape (three threads, deliberately):
  1. capture thread   - keeps only the newest camera frame
  2. detect thread    - runs YOLO on the newest frame as fast as it can
  3. main thread      - draws the last known boxes on the newest frame and
                        pushes it to the browser / window / recorder

Decoupling 2 and 3 is what makes this feel usable on a Pi 4: video stays at
camera rate while detections refresh at whatever the CPU can manage. Boxes lag
inference by one cycle, which is invisible for slow-moving toy vehicles.
"""

from __future__ import annotations

import socket
import sys
import threading
import time
from collections import Counter
from dataclasses import dataclass, field

import cv2

from .camera import open_source
from .config import AppConfig, config_from_args
from .detector import Detection, VehicleDetector
from .overlay import annotate
from .tracker import IouTracker
from .webview import StreamBroker, make_stats, start_server


@dataclass
class Snapshot:
    detections: list[Detection] = field(default_factory=list)
    counts: Counter = field(default_factory=Counter)
    cumulative: Counter | None = None
    detect_fps: float = 0.0


class DetectionWorker(threading.Thread):
    """Runs inference on the newest frame in a loop, publishes latest results."""

    def __init__(self, detector: VehicleDetector, source, tracker: IouTracker | None):
        super().__init__(name="detect", daemon=True)
        self.detector = detector
        self.source = source
        self.tracker = tracker
        self._snapshot = Snapshot(cumulative=tracker.cumulative if tracker else None)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.error: BaseException | None = None

    @property
    def snapshot(self) -> Snapshot:
        with self._lock:
            return self._snapshot

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        last_seq = -1
        ema_fps = 0.0
        try:
            while not self._stop.is_set():
                frame, seq = self.source.read()
                if frame is None or seq == last_seq:
                    time.sleep(0.005)
                    continue
                last_seq = seq

                t0 = time.perf_counter()
                detections = self.detector.detect(frame)
                if self.tracker is not None:
                    detections = self.tracker.update(detections)
                dt = time.perf_counter() - t0

                inst = 1.0 / dt if dt > 0 else 0.0
                ema_fps = inst if ema_fps == 0 else 0.8 * ema_fps + 0.2 * inst

                with self._lock:
                    self._snapshot = Snapshot(
                        detections=detections,
                        counts=Counter(d.label for d in detections),
                        cumulative=(Counter(self.tracker.cumulative)
                                    if self.tracker is not None else None),
                        detect_fps=ema_fps,
                    )
        except BaseException as exc:  # surfaced by the main loop
            self.error = exc


def _lan_ip() -> str:
    """Best-effort local IP, for printing a URL you can actually click."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def _open_writer(path: str, size: tuple[int, int], fps: int):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, float(max(1, fps)), size)
    if not writer.isOpened():
        print(f"[record] could not open {path} for writing, recording disabled")
        return None
    print(f"[record] writing annotated video to {path}")
    return writer


def run(cfg: AppConfig) -> int:
    want_web = cfg.view in ("web", "both")
    want_window = cfg.view in ("window", "both")

    print("[model] loading, first run may download weights...")
    detector = VehicleDetector(
        model=cfg.model,
        imgsz=cfg.imgsz,
        conf=cfg.conf,
        iou=cfg.iou,
        classes=cfg.classes,
        max_det=cfg.max_det,
    )
    print(f"[model] {detector.path} @ imgsz={cfg.imgsz} conf={cfg.conf}")
    print(f"[model] backend: {detector.backend}")
    print(f"[model] counting: {', '.join(detector.class_labels)}")
    if detector.backend != "NCNN":
        print("[model] " + "!" * 60)
        print(f"[model] WARNING: running the {detector.backend} backend. On a Pi this is")
        print("[model]          roughly 5-10x slower than NCNN, so expect about 1 FPS.")
        print("[model]          Build the fast model:  ./setup.sh")
        print("[model] " + "!" * 60)
    detector.warmup(cfg.resolution)

    source = open_source(cfg)
    if not source.wait_for_frame(timeout=15.0):
        print("[camera] no frames arrived. Check the ribbon cable and try "
              "`rpicam-hello`.", file=sys.stderr)
        source.stop()
        return 1
    first, _ = source.read()
    frame_size = (first.shape[1], first.shape[0])
    print(f"[camera] streaming at {frame_size[0]}x{frame_size[1]}")

    tracker = (
        IouTracker(cfg.track_iou, cfg.track_max_missed, cfg.track_min_hits)
        if cfg.track else None
    )
    worker = DetectionWorker(detector, source, tracker)
    worker.start()

    broker: StreamBroker | None = None
    if want_web:
        broker = StreamBroker()
        try:
            start_server(broker, cfg.host, cfg.port)
        except OSError as exc:
            print(f"[web]  cannot serve on {cfg.host}:{cfg.port}: {exc}\n"
                  f"[web]  is another copy already running? Try --port "
                  f"{cfg.port + 1}", file=sys.stderr)
            worker.stop()
            source.stop()
            return 1
        print(f"[web]  open http://{_lan_ip()}:{cfg.port}/  "
              f"(or http://localhost:{cfg.port}/ on the Pi itself)")
        if cfg.host == "0.0.0.0":
            print("[web]  heads up: the stream has no authentication and is "
                  "reachable by anything on your network. Use --host 127.0.0.1 "
                  "if you only view it on the Pi.")

    # Drawing and JPEG-encoding every camera frame is wasted effort: nobody can
    # see 40 fps of a 7 fps detector, and on a Pi 4 that work competes with
    # inference for the same four cores. Cap the output rate instead.
    out_interval = 1.0 / cfg.stream_fps if cfg.stream_fps > 0 else 0.0
    writer_fps = cfg.stream_fps if cfg.stream_fps > 0 else cfg.fps
    writer = _open_writer(cfg.record, frame_size, writer_fps) if cfg.record else None

    window = "Toy Vehicle Detector"
    window_ok = want_window
    last_seq = -1
    cam_ema = 0.0
    last_t = time.perf_counter()
    last_out = 0.0
    last_log = 0.0
    exit_code = 0

    print("[run]  Ctrl+C to stop.")
    try:
        while True:
            if worker.error is not None:
                raise RuntimeError(f"detection failed: {worker.error}") from worker.error
            if source.error is not None:
                raise RuntimeError(f"capture stopped: {source.error}") from source.error

            frame, seq = source.read()
            if frame is None or seq == last_seq:
                time.sleep(0.004)
                continue
            last_seq = seq

            now = time.perf_counter()
            dt = now - last_t
            last_t = now
            if dt > 0:
                inst = 1.0 / dt
                cam_ema = inst if cam_ema == 0 else 0.9 * cam_ema + 0.1 * inst

            # Camera rate is measured on every frame above. Everything below is
            # output work, so it runs only at the capped rate.
            if out_interval and now - last_out < out_interval:
                continue
            last_out = now

            snap = worker.snapshot
            needs_frame = window_ok or writer is not None or (
                broker is not None and broker.has_clients
            )

            if needs_frame:
                canvas = annotate(
                    frame,
                    snap.detections,
                    snap.counts,
                    snap.cumulative,
                    cam_fps=cam_ema,
                    det_fps=snap.detect_fps,
                    show_conf=cfg.show_conf,
                )
            else:
                canvas = frame  # nobody is looking; skip the drawing cost

            if broker is not None:
                broker.publish(
                    canvas,
                    make_stats(snap.counts, snap.cumulative, cam_ema, snap.detect_fps),
                )

            if writer is not None:
                writer.write(canvas)

            if window_ok:
                try:
                    cv2.imshow(window, canvas)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        break
                except cv2.error as exc:
                    print(f"[view] cannot open a window ({exc}). "
                          "Falling back to --view web only.")
                    window_ok = False

            if not window_ok and broker is None and now - last_log > 2.0:
                last_log = now
                total = sum(snap.counts.values())
                detail = ", ".join(f"{k}={v}" for k, v in snap.counts.most_common())
                print(f"[count] now={total} {detail or '-'} | det "
                      f"{snap.detect_fps:.1f} fps")
    except KeyboardInterrupt:
        print("\n[run]  stopping...")
    except RuntimeError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        exit_code = 1
    finally:
        worker.stop()
        source.stop()
        if writer is not None:
            writer.release()
        if want_window:
            cv2.destroyAllWindows()

    snap = worker.snapshot
    if snap.cumulative:
        summary = ", ".join(f"{k}: {v}" for k, v in snap.cumulative.most_common())
        print(f"[total] vehicles seen this session -> {summary} "
              f"(total {sum(snap.cumulative.values())})")
    return exit_code


def main(argv: list[str] | None = None) -> int:
    return run(config_from_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
