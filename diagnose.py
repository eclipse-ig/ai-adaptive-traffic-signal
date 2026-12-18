#!/usr/bin/env python3
"""Work out why detections are missing.

Grabs one frame, runs a single inference with the confidence floor dropped to
almost nothing and every COCO class enabled, then prints exactly what the model
saw. That distinguishes the two very different failure modes:

  * the model sees "car" at 0.18  -> framing is fine, just lower --conf
  * the model sees nothing, or only "cell phone" / "mouse" -> the picture is the
    problem: too close, out of focus, cropped, or too dark

Usage:
  python diagnose.py                        # grab a frame from the Pi camera
  python diagnose.py --image shot.jpg       # or analyse an existing photo
  python diagnose.py --imgsz 640            # try a larger inference size
"""

from __future__ import annotations

import argparse
from collections import Counter

import cv2

from vehicle_counter.config import (DEFAULT_CLASSES, DEFAULT_CONF, DEFAULT_MODEL,
                                   AppConfig)
from vehicle_counter.detector import VehicleDetector
from vehicle_counter.overlay import draw_detections

VEHICLES = set(DEFAULT_CLASSES)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image", default=None, help="analyse this file instead of the camera")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--imgsz", type=int, default=320)
    p.add_argument("--floor", type=float, default=0.02,
                   help="confidence floor for the diagnostic pass")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--focus", type=float, default=None,
                   help="manual focus in dioptres (1/metres), e.g. 4.0 for ~25 cm")
    p.add_argument("--source", default=None, help="USB index or video file")
    p.add_argument("--out", default="diagnose", help="prefix for the saved images")
    p.add_argument("--sweep", action="store_true",
                   help="also try several inference sizes, to see whether a bigger "
                        "one finds the vehicles (and what it costs in speed)")
    p.add_argument("--sweep-model", default="yolo26n.pt",
                   help="model for the sweep; must be .pt, since an NCNN export has "
                        "its input size baked in")
    p.add_argument("--sweep-sizes", type=int, nargs="*", default=[320, 480, 640])
    return p.parse_args()


def grab_frame(args: argparse.Namespace):
    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            raise SystemExit(f"could not read {args.image}")
        print(f"[frame] loaded {args.image}  {frame.shape[1]}x{frame.shape[0]}")
        return frame

    from vehicle_counter.camera import open_source

    cfg = AppConfig(width=args.width, height=args.height,
                    focus=args.focus, source=args.source)
    src = open_source(cfg)
    try:
        if not src.wait_for_frame(timeout=15.0):
            raise SystemExit("no frame from the camera; try rpicam-hello")
        frame, _ = src.read()
        frame = frame.copy()
    finally:
        src.stop()
    print(f"[frame] captured {frame.shape[1]}x{frame.shape[0]} from the camera")
    return frame


def report_sharpness(frame) -> None:
    """Variance of Laplacian: a rough focus/blur score."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
    brightness = float(gray.mean())
    verdict = "looks blurry" if sharpness < 100 else "looks sharp enough"
    print(f"[image] sharpness {sharpness:7.1f} ({verdict})")
    print(f"[image] brightness {brightness:6.1f} / 255", end="")
    if brightness < 50:
        print("  <- quite dark, add light")
    elif brightness > 200:
        print("  <- very bright, may be blown out")
    else:
        print()


def run_sweep(frame, args: argparse.Namespace) -> None:
    """Same frame, several inference sizes. Shows whether resolution is the limit
    and what the extra accuracy costs in time on this hardware."""
    import time

    print(f"\n[sweep] {args.sweep_model}: inference size vs best vehicle score")
    detector = VehicleDetector(model=args.sweep_model, imgsz=args.sweep_sizes[0],
                               conf=args.floor, iou=0.45, classes=(), max_det=100)
    if detector.backend == "NCNN":
        print("        NCNN has a fixed input size, so this sweep is meaningless.")
        print("        Re-run with --sweep-model yolo26n.pt")
        return

    best_overall = (0.0, None)
    for size in args.sweep_sizes:
        detector.imgsz = size
        start = time.perf_counter()
        results = detector.detect(frame)
        elapsed = time.perf_counter() - start
        vehicles = [d for d in results if d.label.lower() in VEHICLES]
        if vehicles:
            best = max(vehicles, key=lambda d: d.conf)
            labels = Counter(d.label for d in vehicles if d.conf >= 0.25)
            summary = (f"best {best.label} {best.conf:5.1%}   "
                       f"{len(vehicles)} candidate(s), "
                       f"{dict(labels) if labels else 'none'} above 25%")
            if best.conf > best_overall[0]:
                best_overall = (best.conf, size)
        else:
            summary = "no vehicle classes at all"
        print(f"        imgsz {size:4d}  {elapsed * 1000:7.0f} ms   {summary}")

    if best_overall[1] is not None:
        print(f"        -> best at imgsz {best_overall[1]} ({best_overall[0]:.1%})")
        if best_overall[1] != args.sweep_sizes[0]:
            print(f"        Rebuild NCNN at that size:")
            print(f"          rm -rf models && IMGSZ={best_overall[1]} ./setup.sh")
            print(f"          ./run.sh --imgsz {best_overall[1]}")


def main() -> int:
    args = parse_args()
    frame = grab_frame(args)
    h, w = frame.shape[:2]
    report_sharpness(frame)

    print(f"[model] {args.model} @ imgsz={args.imgsz}, conf floor {args.floor}, all classes")
    detector = VehicleDetector(model=args.model, imgsz=args.imgsz, conf=args.floor,
                               iou=0.45, classes=(), max_det=100)
    detections = detector.detect(frame)
    detections.sort(key=lambda d: d.conf, reverse=True)

    print(f"\n[raw] {len(detections)} detection(s) above {args.floor}:")
    if not detections:
        print("      nothing at all.")
    for d in detections[:25]:
        area = 100.0 * (d.x2 - d.x1) * (d.y2 - d.y1) / (w * h)
        tag = "VEHICLE" if d.label.lower() in VEHICLES else "       "
        print(f"      {tag}  {d.label:<14} {d.conf:5.1%}   "
              f"box=({d.x1:4d},{d.y1:4d})-({d.x2:4d},{d.y2:4d})  {area:4.1f}% of frame")

    vehicles = [d for d in detections if d.label.lower() in VEHICLES]
    print("\n[verdict]")
    if not detections:
        print("  The model sees nothing. This is a picture problem, not a threshold")
        print("  problem. Move the camera back so whole vehicles fit with space around")
        print("  them, add light, and check focus (--focus 4.0 for ~25 cm).")
    elif not vehicles:
        others = Counter(d.label for d in detections)
        print(f"  Detections exist but none are vehicles: {dict(others)}")
        print("  The shapes are being read as something else. Try a plainer background,")
        print("  a side-on view of the whole vehicle, and more distance.")
    else:
        best = max(d.conf for d in vehicles)
        counts = Counter(d.label for d in vehicles)
        print(f"  Found {len(vehicles)} vehicle(s): {dict(counts)}, best score {best:.1%}")
        if best < DEFAULT_CONF:
            suggested = max(0.10, round(best - 0.05, 2))
            print(f"  The live view uses --conf {DEFAULT_CONF}, which filters these out.")
            print(f"  Run:  ./run.sh --conf {suggested}")
            if suggested < 0.15:
                print("  Scores this low are unreliable though. A lower angle and a")
                print("  bigger car in frame help far more than the threshold does.")
        else:
            print(f"  These pass the default --conf {DEFAULT_CONF}, so the live view")
            print("  should show them. If not, check the camera sees this same view.")

    if args.sweep:
        run_sweep(frame, args)

    raw_path, ann_path = f"{args.out}_raw.jpg", f"{args.out}_annotated.jpg"
    cv2.imwrite(raw_path, frame)
    cv2.imwrite(ann_path, draw_detections(frame.copy(), detections, show_conf=True,
                                          show_ids=False))
    print(f"\n[saved] {raw_path} and {ann_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
