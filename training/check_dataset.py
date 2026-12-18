#!/usr/bin/env python3
"""Step 3 (on your laptop): validate the dataset before spending time training.

Catches the mistakes that silently ruin a training run: class ids that do not
exist, coordinates outside 0-1, zero-size boxes, images with no label file, label
files with no image, and a class balance so skewed the model will ignore the rare
class. Also renders a grid of labelled samples so you can confirm the boxes sit
where you expect.

Usage:
    python training/check_dataset.py
    python training/check_dataset.py --samples 24
"""

from __future__ import annotations

import argparse
import random
from collections import Counter

import cv2
import numpy as np

from common import (IMAGES_DIR, LABELS_DIR, TRAINING_DIR, label_path_for,  # noqa: E402
                    list_images, load_classes, read_label, yolo_to_xyxy)

# BGR, the project's class palette in id order (car blue, truck orange, ...)
COLORS = [(229, 135, 57), (38, 89, 217), (112, 158, 25), (0, 133, 201),
          (129, 81, 213), (12, 163, 12)]

# labelImg keeps its class list next to the labels it saves
TOOL_CLASSES_FILE = "classes.txt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", default=str(IMAGES_DIR))
    p.add_argument("--labels", default=str(LABELS_DIR))
    p.add_argument("--samples", type=int, default=12,
                   help="how many labelled images to render into the preview grid")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--allow-background", action="store_true",
                   help="accept more than 15%% empty (no-vehicle) label files, once "
                        "you have checked that those photos really show no vehicle")
    return p.parse_args()


# Background (empty-label) photos help in small numbers. Above this share it is
# far more likely that an auto-labeller missed vehicles and saved "nothing here"
# for photos that do show one, which teaches the model to ignore them.
MAX_BACKGROUND_SHARE = 0.15


def main() -> int:
    args = parse_args()
    from pathlib import Path

    images_dir, labels_dir = Path(args.images), Path(args.labels)
    classes = load_classes()
    images = list_images(images_dir)
    if not images:
        raise SystemExit(f"no images in {images_dir}")

    per_class: Counter[str] = Counter()
    box_count = 0
    unlabelled: list[str] = []
    background: list[str] = []
    problems: list[str] = []
    sizes: list[float] = []
    labelled_images = []

    for image_path in images:
        label_file = label_path_for(image_path, labels_dir)
        if not label_file.exists():
            unlabelled.append(image_path.name)
            continue
        try:
            rows = read_label(label_file)
        except ValueError as exc:
            problems.append(str(exc))
            continue

        if not rows:
            background.append(image_path.name)
            continue

        for cls, cx, cy, w, h in rows:
            box_count += 1
            if not 0 <= cls < len(classes):
                problems.append(f"{label_file.name}: class id {cls} not in 0..{len(classes) - 1}")
                continue
            per_class[classes[cls]] += 1
            if not all(0.0 <= v <= 1.0 for v in (cx, cy, w, h)):
                problems.append(f"{label_file.name}: coords outside 0-1 -> "
                                f"{cx:.3f} {cy:.3f} {w:.3f} {h:.3f}")
            if w <= 0.001 or h <= 0.001:
                problems.append(f"{label_file.name}: zero-size box")
            if cx - w / 2 < -0.01 or cx + w / 2 > 1.01 or \
               cy - h / 2 < -0.01 or cy + h / 2 > 1.01:
                problems.append(f"{label_file.name}: box runs outside the image")
            sizes.append(w * h)
        labelled_images.append(image_path)

    # orphan labels. labelImg writes its own classes.txt into the labels folder;
    # that is not a label file, so it is checked separately below.
    image_stems = {p.stem for p in images}
    orphans = [p.name for p in sorted(labels_dir.glob("*.txt"))
               if p.stem not in image_stems and p.name != TOOL_CLASSES_FILE
               ] if labels_dir.exists() else []

    # labelImg saves class ids by the order in ITS classes.txt. If that order
    # differs from training/classes.txt, every label edited there carries the
    # wrong class, silently. One being a prefix of the other is fine: that is
    # just a class appended on one side.
    tool_classes_path = labels_dir / TOOL_CLASSES_FILE
    if tool_classes_path.exists():
        tool_classes = [line.strip() for line in
                        tool_classes_path.read_text(encoding="utf8").splitlines()
                        if line.strip()]
        shared = min(len(tool_classes), len(classes))
        if tool_classes[:shared] != classes[:shared]:
            problems.append(
                f"{TOOL_CLASSES_FILE} in the labels folder lists {tool_classes}, but "
                f"training/classes.txt lists {classes}. Labels edited in labelImg "
                f"would carry the wrong class ids; make the two files match")

    print(f"[images]  {len(images)} total, {len(labelled_images)} with boxes")
    print(f"[boxes]   {box_count} across {len(per_class)} class(es)")
    for name in classes:
        n = per_class.get(name, 0)
        share = (100.0 * n / box_count) if box_count else 0.0
        bar = "#" * int(share / 2)
        print(f"            {name:<12} {n:5d}  {share:5.1f}%  {bar}")

    if sizes:
        sizes.sort()
        median = sizes[len(sizes) // 2]
        print(f"[size]    median box covers {median * 100:.1f}% of the frame "
              f"(smallest {sizes[0] * 100:.1f}%, largest {sizes[-1] * 100:.1f}%)")
        if median < 0.01:
            print("            these are small; consider filling more of the frame")

    ok = True
    if unlabelled:
        ok = False
        print(f"\n[warn]    {len(unlabelled)} image(s) have no label file at all:")
        for name in unlabelled[:8]:
            print(f"            {name}")
        if len(unlabelled) > 8:
            print(f"            ... and {len(unlabelled) - 8} more")
        print("            run autolabel.py, or label them by hand, or delete them")

    if background:
        share = len(background) / len(images)
        too_many = share > MAX_BACKGROUND_SHARE and not args.allow_background
        tag = "[warn]   " if too_many else "[info]   "
        print(f"\n{tag} {len(background)} image(s) ({share:.0%}) have an empty label "
              f"file, i.e. 'no vehicle in this photo'.")
        print("            Training treats them as background. A few genuine ones help;")
        print("            but a photo that DOES show a vehicle, saved empty because the")
        print("            auto-labeller missed it, teaches the model to ignore that car.")
        if too_many:
            ok = False
            print(f"            That is more than {MAX_BACKGROUND_SHARE:.0%} of the set. Open "
                  f"these in labelImg and box any")
            print("            vehicle they show (or pass --allow-background once checked):")
            for i in range(0, len(background), 6):
                print("              " + "  ".join(background[i:i + 6]))

    if orphans:
        ok = False
        print(f"\n[warn]    {len(orphans)} label file(s) with no matching image: "
              f"{', '.join(orphans[:5])}")

    if problems:
        ok = False
        print(f"\n[error]   {len(problems)} malformed label(s):")
        for msg in problems[:15]:
            print(f"            {msg}")
        if len(problems) > 15:
            print(f"            ... and {len(problems) - 15} more")

    if box_count and len(per_class) > 1:
        counts = [per_class.get(n, 0) for n in classes]
        if min(counts) and max(counts) / min(counts) > 10:
            print("\n[warn]    classes are very unbalanced (more than 10:1). The rare")
            print("            class will be under-learned; capture more of it.")
        if 0 in counts:
            missing = [n for n, c in zip(classes, counts) if c == 0]
            print(f"\n[warn]    no examples at all for: {', '.join(missing)}")
            print("            either capture some, or remove them from classes.txt")

    # sample grid
    if labelled_images and args.samples > 0:
        random.seed(args.seed)
        picks = random.sample(labelled_images, min(args.samples, len(labelled_images)))
        tiles = []
        for image_path in picks:
            frame = cv2.imread(str(image_path))
            if frame is None:
                continue
            h, w = frame.shape[:2]
            for cls, cx, cy, bw, bh in read_label(label_path_for(image_path, labels_dir)):
                x1, y1, x2, y2 = yolo_to_xyxy(cx, cy, bw, bh, w, h)
                color = COLORS[cls % len(COLORS)]
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                name = classes[cls] if 0 <= cls < len(classes) else f"?{cls}"
                cv2.putText(frame, name, (x1, max(14, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
            tiles.append(cv2.resize(frame, (320, 240)))

        if tiles:
            cols = 4
            while len(tiles) % cols:
                tiles.append(np.zeros_like(tiles[0]))
            grid = np.vstack([np.hstack(tiles[i:i + cols])
                              for i in range(0, len(tiles), cols)])
            out = TRAINING_DIR / "check_samples.jpg"
            cv2.imwrite(str(out), grid)
            print(f"\n[preview] {out}  <- open this and confirm the boxes look right")

    print()
    if ok and not problems:
        print("[ready]   dataset looks usable. Next:  python training/train.py")
    else:
        print("[fix]     sort the warnings above before training")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
