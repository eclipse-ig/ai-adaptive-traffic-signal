"""Runtime configuration and CLI parsing."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

# COCO class names that count as vehicles.
DEFAULT_CLASSES = ("car", "truck", "bus", "motorcycle", "bicycle", "train")

# Measured on real die-cast photos, a COCO model scores toy cars far lower than
# real ones: ~95% for a single car filling the frame side-on, but 20-60% for
# smaller cars seen from above, and nothing at all when they get small. 0.25 is a
# workable compromise; the usual 0.35 filters out most toys.
DEFAULT_CONF = 0.25

# NCNN is the fastest export format on ARM; setup.sh builds this directory.
DEFAULT_MODEL = "models/yolo26n_ncnn_model"
FALLBACK_MODEL = "yolo26n.pt"  # auto-downloaded by ultralytics if needed


@dataclass
class AppConfig:
    """Everything the pipeline needs to run, in one place."""

    # model / inference
    model: str = DEFAULT_MODEL
    imgsz: int = 320
    conf: float = DEFAULT_CONF
    iou: float = 0.45
    classes: tuple[str, ...] = DEFAULT_CLASSES
    max_det: int = 50

    # camera
    width: int = 640
    height: int = 480
    fps: int = 30
    hflip: bool = False
    vflip: bool = False
    rotate: int = 0
    swap_rb: bool = False
    focus: float | None = None  # dioptres (1 / distance_m); None = continuous AF
    source: str | None = None  # video file / USB index instead of the Pi camera

    # output
    view: str = "web"  # web | window | both | none
    host: str = "0.0.0.0"
    port: int = 8000
    record: str | None = None
    show_conf: bool = True
    stream_fps: float = 12.0  # cap on annotate+encode work; 0 = every frame

    # counting
    track: bool = True
    track_iou: float = 0.3
    track_max_missed: int = 15
    track_min_hits: int = 3

    extra: dict = field(default_factory=dict)

    @property
    def resolution(self) -> tuple[int, int]:
        return (self.width, self.height)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="vehicle-counter",
        description=(
            "Detect toy vehicles with YOLO on a Raspberry Pi and show live "
            "per-type counts. Streams to a browser by default so it stays "
            "usable over Raspberry Pi Connect."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    m = p.add_argument_group("model")
    m.add_argument("--model", default=DEFAULT_MODEL,
                   help="NCNN model dir, .pt/.onnx file, or bare name to download")
    m.add_argument("--imgsz", type=int, default=320,
                   help="inference size; 320 is the sweet spot on a Pi 4")
    m.add_argument("--conf", type=float, default=DEFAULT_CONF,
                   help="confidence threshold; toys score much lower than real "
                        "vehicles, so this is deliberately below the usual 0.35")
    m.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    m.add_argument("--classes", nargs="*", default=list(DEFAULT_CLASSES),
                   help="class names to keep ('all' disables filtering)")
    m.add_argument("--max-det", type=int, default=50, help="max detections per frame")

    c = p.add_argument_group("camera")
    c.add_argument("--width", type=int, default=640, help="capture width")
    c.add_argument("--height", type=int, default=480, help="capture height")
    c.add_argument("--fps", type=int, default=30, help="requested capture frame rate")
    c.add_argument("--hflip", action="store_true", help="mirror horizontally")
    c.add_argument("--vflip", action="store_true", help="mirror vertically")
    c.add_argument("--rotate", type=int, choices=(0, 90, 180, 270), default=0,
                   help="rotate frames after capture")
    c.add_argument("--swap-rb", action="store_true",
                   help="swap red/blue if colours look inverted")
    c.add_argument("--focus", type=float, default=None,
                   help="manual focus in dioptres (1/metres), e.g. 5.0 for ~20 cm; "
                        "omit for continuous autofocus")
    c.add_argument("--source", default=None,
                   help="use a video file or USB camera index instead of the Pi camera")

    o = p.add_argument_group("output")
    o.add_argument("--view", choices=("web", "window", "both", "none"), default="web",
                   help="web = browser stream, window = local OpenCV window")
    o.add_argument("--host", default="0.0.0.0", help="web server bind address")
    o.add_argument("--port", type=int, default=8000, help="web server port")
    o.add_argument("--record", default=None, help="also write annotated video to this .mp4")
    o.add_argument("--hide-conf", action="store_true", help="omit confidence in labels")
    o.add_argument("--stream-fps", type=float, default=12.0,
                   help="cap the output rate; drawing and JPEG encoding above this "
                        "just steals CPU from detection (0 = no cap)")

    t = p.add_argument_group("counting")
    t.add_argument("--no-track", action="store_true",
                   help="disable ID tracking (drops the cumulative 'total seen' count)")
    t.add_argument("--track-iou", type=float, default=0.3,
                   help="IoU needed to link a box to an existing track")
    t.add_argument("--track-max-missed", type=int, default=15,
                   help="frames a track survives without a match")
    t.add_argument("--track-min-hits", type=int, default=3,
                   help="frames a track must persist before it counts as a new vehicle")

    return p


def config_from_args(argv: list[str] | None = None) -> AppConfig:
    args = build_parser().parse_args(argv)

    classes = tuple(str(c).lower() for c in args.classes)
    if not classes or "all" in classes:
        classes = ()

    return AppConfig(
        model=args.model,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        classes=classes,
        max_det=args.max_det,
        width=args.width,
        height=args.height,
        fps=args.fps,
        hflip=args.hflip,
        vflip=args.vflip,
        rotate=args.rotate,
        swap_rb=args.swap_rb,
        focus=args.focus,
        source=args.source,
        view=args.view,
        host=args.host,
        port=args.port,
        record=args.record,
        show_conf=not args.hide_conf,
        stream_fps=max(0.0, args.stream_fps),
        track=not args.no_track,
        track_iou=args.track_iou,
        track_max_missed=args.track_max_missed,
        track_min_hits=args.track_min_hits,
    )
