#!/usr/bin/env python3
"""Step 2 (on your laptop): pre-label the photos with an open-vocabulary model.

A plain COCO model scores die-cast toys at noise level, but YOLO-World prompted
with "toy car" finds them reliably. It is far too heavy for a Pi, which is fine:
this runs once, on your laptop, and only produces labels.

The output is a draft. Always review it with check_dataset.py and fix mistakes in
a labelling tool before training.

Usage:
    python training/autolabel.py                 # label everything unlabelled
    python training/autolabel.py --overwrite     # redo labels that already exist
    python training/autolabel.py --preview 12    # also write annotated samples
"""

from __future__ import annotations

import argparse
from collections import Counter

import cv2

from common import (IMAGES_DIR, LABELS_DIR, TRAINING_DIR, label_path_for,  # noqa: E402
                    list_images, load_classes, load_prompts, write_label,
                    xyxy_to_yolo)

from vehicle_counter.tracker import iou  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="yolov8s-worldv2.pt",
                   help="open-vocabulary model; downloads on first use (~340 MB)")
    p.add_argument("--images", default=str(IMAGES_DIR))
    p.add_argument("--labels", default=str(LABELS_DIR))
    p.add_argument("--conf", type=float, default=0.15,
                   help="keep detections above this score")
    p.add_argument("--iou", type=float, default=0.5,
                   help="merge boxes overlapping more than this, keeping the best "
                        "scoring prompt (one object should get one label)")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--min-area", type=float, default=0.003,
                   help="drop boxes smaller than this fraction of the frame")
    p.add_argument("--max-area", type=float, default=0.75,
                   help="drop boxes larger than this fraction (usually the table)")
    p.add_argument("--overwrite", action="store_true",
                   help="replace existing label files instead of skipping them")
    p.add_argument("--write-empty", action="store_true",
                   help="write an empty label file when nothing is found, marking "
                        "the photo as a no-vehicle background example. Off by "
                        "default: a miss is far more often a vehicle the model "
                        "failed to see, and training on it as background "
                        "teaches the model to ignore that vehicle")
    p.add_argument("--preview", type=int, default=8,
                   help="how many annotated samples to save for eyeballing")
    return p.parse_args()


def dedupe(detections: list[tuple[float, int, tuple[int, int, int, int]]],
           iou_threshold: float):
    """Class-agnostic NMS. One physical object often matches several prompts
    ("toy car" and "toy truck" both fire), so keep only the best-scoring one."""
    kept: list[tuple[float, int, tuple[int, int, int, int]]] = []
    for conf, cls_id, box in sorted(detections, key=lambda d: d[0], reverse=True):
        if all(iou(box, other[2]) < iou_threshold for other in kept):
            kept.append((conf, cls_id, box))
    return kept


def main() -> int:
    args = parse_args()
    from pathlib import Path

    images_dir, labels_dir = Path(args.images), Path(args.labels)
    labels_dir.mkdir(parents=True, exist_ok=True)

    classes = load_classes()
    prompt_map = load_prompts()

    # flatten to the prompt list the model wants, remembering which class each
    # prompt belongs to
    prompts: list[str] = []
    prompt_class: list[int] = []
    for cls_id, name in enumerate(classes):
        for prompt in prompt_map[name]:
            prompts.append(prompt)
            prompt_class.append(cls_id)

    images = list_images(images_dir)
    if not images:
        raise SystemExit(f"no images in {images_dir}. Run capture.py on the Pi first.")

    todo = images if args.overwrite else [
        p for p in images if not label_path_for(p, labels_dir).exists()]
    skipped = len(images) - len(todo)

    print(f"[classes] {', '.join(f'{i}={n}' for i, n in enumerate(classes))}")
    print(f"[prompts] {len(prompts)}: {', '.join(prompts)}")
    print(f"[images]  {len(images)} found, {len(todo)} to label"
          + (f", {skipped} already labelled (use --overwrite to redo)" if skipped else ""))
    if not todo:
        return 0

    from ultralytics import YOLOWorld

    print(f"[model]   loading {args.model}")
    model = YOLOWorld(args.model)
    model.set_classes(prompts)

    per_class: Counter[str] = Counter()
    empty: list[str] = []
    previews: list = []

    for n, image_path in enumerate(todo, 1):
        frame = cv2.imread(str(image_path))
        if frame is None:
            print(f"  !! could not read {image_path.name}")
            continue
        h, w = frame.shape[:2]

        result = model.predict(frame, conf=args.conf, imgsz=args.imgsz,
                               verbose=False)[0]
        raw = []
        if result.boxes is not None and len(result.boxes):
            for conf, prompt_idx, box in zip(result.boxes.conf, result.boxes.cls,
                                             result.boxes.xyxy):
                x1, y1, x2, y2 = (int(v) for v in box)
                area = ((x2 - x1) * (y2 - y1)) / float(w * h)
                if not (args.min_area <= area <= args.max_area):
                    continue
                raw.append((float(conf), prompt_class[int(prompt_idx)], (x1, y1, x2, y2)))

        kept = dedupe(raw, args.iou)
        rows = []
        for conf, cls_id, (x1, y1, x2, y2) in kept:
            rows.append((cls_id, *xyxy_to_yolo(x1, y1, x2, y2, w, h)))
            per_class[classes[cls_id]] += 1

        label_file = label_path_for(image_path, labels_dir)
        if rows or args.write_empty:
            write_label(label_file, rows)
        elif label_file.exists():
            # --overwrite on a photo that now finds nothing: drop the stale
            # labels rather than keep boxes the model no longer agrees with
            label_file.unlink()
        if not rows:
            empty.append(image_path.name)

        if len(previews) < args.preview and rows:
            annotated = frame.copy()
            for conf, cls_id, (x1, y1, x2, y2) in kept:
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (60, 220, 90), 2)
                cv2.putText(annotated, f"{classes[cls_id]} {conf:.0%}", (x1, max(14, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 220, 90), 1, cv2.LINE_AA)
            previews.append(cv2.resize(annotated, (320, 240)))

        if n % 10 == 0 or n == len(todo):
            print(f"  [{n:4d}/{len(todo)}] {image_path.name}: {len(rows)} box(es)")

    print(f"\n[boxes]   {sum(per_class.values())} total -> {dict(per_class)}")
    if empty:
        print(f"[missed]  {len(empty)} image(s) got no boxes"
              + ("" if args.write_empty else " and were left UNLABELLED") + ".")
        print("          Open each in labelImg: draw the boxes it missed, or, if the")
        print("          photo really has no vehicle, just save it (that writes an")
        print("          empty label = a deliberate background example). Re-running")
        print("          with a lower --conf may also catch some. These need a look:")
        for name in empty[:10]:
            print(f"            {name}")
        if len(empty) > 10:
            print(f"            ... and {len(empty) - 10} more")

    if previews:
        import numpy as np

        cols = 4
        while len(previews) % cols:
            previews.append(np.zeros_like(previews[0]))
            
        grid = np.vstack([np.hstack(previews[i:i + cols])
                          for i in range(0, len(previews), cols)])
        out = TRAINING_DIR / "autolabel_preview.jpg"
        cv2.imwrite(str(out), grid)
        print(f"[preview] {out}")

    print("\n[next]    review the labels, then:  python training/check_dataset.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
