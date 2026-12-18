#!/usr/bin/env python3
"""Step 1 (on the Pi): collect training photos from the camera.

Saves a frame every few seconds so you can rearrange the cars between shots.
Near-identical frames are skipped, because 250 photos of an unchanged scene teach
the model nothing. A browser preview shows what the camera sees while you work.

Usage on the Pi:
    source venv/bin/activate
    python training/capture.py --count 250 --interval 2

Then open the printed URL to watch the framing. Ctrl+C stops early and keeps
whatever has been saved.
"""

from __future__ import annotations

import argparse
import time

import cv2
import numpy as np

from common import IMAGES_DIR, list_images  # noqa: E402  (sets up sys.path)

from vehicle_counter.camera import open_source  # noqa: E402
from vehicle_counter.config import AppConfig  # noqa: E402

ADVICE = [
    "move the cars to new spots and rotate them",
    "change the camera angle a little",
    "try a lower, more side-on view",
    "move one car closer to the camera",
    "put two cars overlapping / touching",
    "change the lighting, or move a lamp",
    "leave only one car in the frame",
    "tilt the camera so the cars sit off-centre",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--count", type=int, default=250, help="how many photos to keep")
    p.add_argument("--interval", type=float, default=2.0, help="seconds between shots")
    p.add_argument("--out", default=str(IMAGES_DIR), help="output folder")
    p.add_argument("--prefix", default="cap", help="filename prefix")
    p.add_argument("--min-change", type=float, default=5.0,
                   help="mean pixel change required vs the last saved frame "
                        "(0 disables the duplicate check)")
    p.add_argument("--max-motion", type=float, default=2.0,
                   help="only shoot once the scene is still: frame-to-frame change "
                        "must stay below this for --settle seconds. Stops a moving "
                        "hand or a blurred car being saved (0 disables)")
    p.add_argument("--settle", type=float, default=0.6,
                   help="seconds the scene must stay still before a shot")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--focus", type=float, default=None,
                   help="manual focus in dioptres, e.g. 4.0 for ~25 cm")
    p.add_argument("--rotate", type=int, choices=(0, 90, 180, 270), default=0)
    p.add_argument("--source", default=None, help="USB index or video file instead")
    p.add_argument("--port", type=int, default=8001, help="preview server port")
    p.add_argument("--no-preview", action="store_true", help="skip the browser preview")
    return p.parse_args()


def thumbnail(frame: np.ndarray) -> np.ndarray:
    """Small blurred greyscale version, for a noise-tolerant change score."""
    small = cv2.resize(frame, (64, 48), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (3, 3), 0)


def change_score(a: np.ndarray | None, b: np.ndarray) -> float:
    if a is None:
        return 255.0
    return float(np.mean(cv2.absdiff(a, b)))


def main() -> int:
    args = parse_args()
    from pathlib import Path

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    existing = list_images(out_dir)
    start_index = 1
    if existing:
        # carry on numbering rather than overwriting an earlier session
        digits = [int(p.stem.rsplit("_", 1)[-1]) for p in existing
                  if p.stem.rsplit("_", 1)[-1].isdigit()]
        start_index = (max(digits) + 1) if digits else len(existing) + 1
        print(f"[out]  {len(existing)} photo(s) already in {out_dir}, "
              f"continuing from {start_index:04d}")

    cfg = AppConfig(width=args.width, height=args.height, focus=args.focus,
                    rotate=args.rotate, source=args.source)
    source = open_source(cfg)
    if not source.wait_for_frame(timeout=15.0):
        print("[camera] no frames; try rpicam-hello")
        source.stop()
        return 1

    broker = None
    if not args.no_preview:
        # The preview is a convenience, not a requirement. Flask being absent must
        # not cost you a capture session, so degrade instead of raising.
        try:
            from vehicle_counter.webview import StreamBroker, start_server

            broker = StreamBroker(jpeg_quality=60)
            start_server(broker, "0.0.0.0", args.port)
        except ImportError as exc:
            broker = None
            print(f"[web]  preview unavailable: {exc}")
            print("[web]  install it with 'pip install flask', or pass "
                  "--no-preview to silence this")
        except OSError as exc:
            broker = None
            print(f"[web]  could not bind port {args.port}: {exc}")
            print("[web]  continuing without the preview")

        if broker is not None:
            import socket

            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                s.connect(("8.8.8.8", 80))
                ip = s.getsockname()[0]
            except OSError:
                ip = "127.0.0.1"
            finally:
                s.close()
            print(f"[web]  preview at http://{ip}:{args.port}/  "
                  f"(unauthenticated, LAN only)")

    print(f"[plan] {args.count} photos, one every {args.interval}s. "
          f"Rearrange the cars between shots.")
    print("[plan] Ctrl+C to stop early and keep what you have.\n")

    saved = 0
    last_thumb = None
    next_shot = time.monotonic() + args.interval
    waiting_logged = False
    # stillness: compare each NEW camera frame with the one before it
    prev_seq = -1
    prev_live_thumb = None
    still_since: float | None = None
    motion_logged = False

    try:
        while saved < args.count:
            frame, seq = source.read()
            if frame is None:
                time.sleep(0.02)
                continue

            now = time.monotonic()
            remaining = next_shot - now

            if seq != prev_seq:
                prev_seq = seq
                live = thumbnail(frame)
                moving = (prev_live_thumb is not None and args.max_motion > 0
                          and change_score(prev_live_thumb, live) >= args.max_motion)
                prev_live_thumb = live
                if moving:
                    still_since = None
                elif still_since is None:
                    still_since = now

            if broker is not None:
                preview = frame.copy()
                label = (f"saved {saved}/{args.count}" if remaining <= 0
                         else f"saved {saved}/{args.count}   next in {remaining:3.1f}s")
                cv2.rectangle(preview, (0, 0), (preview.shape[1], 30), (0, 0, 0), -1)
                cv2.putText(preview, label, (10, 21), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (255, 255, 255), 1, cv2.LINE_AA)
                broker.publish(preview, {"counts": {}, "total_now": saved,
                                         "total_seen": args.count,
                                         "detect_fps": None, "camera_fps": None})

            if remaining > 0:
                time.sleep(min(0.05, remaining))
                continue

            # Never shoot mid-movement: a hand placing a car passes the
            # "scene changed" test, but the photo is a blur of fingers.
            if args.max_motion > 0 and (still_since is None
                                        or now - still_since < args.settle):
                if not motion_logged:
                    print("  waiting for the scene to settle (hands out of shot)")
                    motion_logged = True
                time.sleep(0.03)
                continue
            motion_logged = False

            thumb = thumbnail(frame)
            score = change_score(last_thumb, thumb)
            if args.min_change > 0 and score < args.min_change:
                if not waiting_logged:
                    print(f"  scene unchanged (change {score:4.1f} < {args.min_change}); "
                          f"move something")
                    waiting_logged = True
                time.sleep(0.2)
                continue
            waiting_logged = False

            path = out_dir / f"{args.prefix}_{start_index + saved:04d}.jpg"
            cv2.imwrite(str(path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            saved += 1
            last_thumb = thumb
            next_shot = time.monotonic() + args.interval

            note = ""
            if saved % 15 == 0:
                note = "   <- " + ADVICE[(saved // 15 - 1) % len(ADVICE)]
            print(f"  [{saved:4d}/{args.count}] {path.name}  change {score:5.1f}{note}")
    except KeyboardInterrupt:
        print("\n[stop] interrupted")
    finally:
        source.stop()

    total = len(list_images(out_dir))
    print(f"\n[done] saved {saved} this session, {total} photo(s) total in {out_dir}")
    if total < 100:
        print("[hint] aim for at least 150-200 for a solid model")
    print("[next] copy the folder to your laptop, then run autolabel.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
