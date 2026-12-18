"""Shared helpers for the training scripts."""

from __future__ import annotations

import sys
from pathlib import Path

TRAINING_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TRAINING_DIR.parent

# training/ scripts reuse the camera and overlay code from the main package
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

IMAGES_DIR = TRAINING_DIR / "data" / "images"
LABELS_DIR = TRAINING_DIR / "data" / "labels"
DATASET_DIR = TRAINING_DIR / "dataset"
CLASSES_FILE = TRAINING_DIR / "classes.txt"
PROMPTS_FILE = TRAINING_DIR / "prompts.txt"

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


def load_classes() -> list[str]:
    """Class names in id order. Line number == class id."""
    if not CLASSES_FILE.exists():
        raise SystemExit(f"missing {CLASSES_FILE}")
    names = [line.strip() for line in CLASSES_FILE.read_text(encoding="utf8").splitlines()
             if line.strip() and not line.startswith("#")]
    if not names:
        raise SystemExit(f"{CLASSES_FILE} has no class names")
    if len(set(names)) != len(names):
        raise SystemExit(f"{CLASSES_FILE} has duplicate names: {names}")
    return names


def load_prompts() -> dict[str, list[str]]:
    """Map class name -> list of text prompts, validated against classes.txt."""
    classes = load_classes()
    if not PROMPTS_FILE.exists():
        return {name: [f"toy {name}"] for name in classes}

    mapping: dict[str, list[str]] = {}
    for lineno, raw in enumerate(PROMPTS_FILE.read_text(encoding="utf8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise SystemExit(f"{PROMPTS_FILE}:{lineno}: expected 'class = prompt | prompt'")
        name, _, rhs = line.partition("=")
        name = name.strip()
        if name not in classes:
            raise SystemExit(
                f"{PROMPTS_FILE}:{lineno}: '{name}' is not in classes.txt ({classes})")
        prompts = [p.strip() for p in rhs.split("|") if p.strip()]
        if not prompts:
            raise SystemExit(f"{PROMPTS_FILE}:{lineno}: no prompts for '{name}'")
        mapping.setdefault(name, []).extend(prompts)

    missing = [n for n in classes if n not in mapping]
    if missing:
        raise SystemExit(f"{PROMPTS_FILE}: no prompts for {missing}")
    return mapping


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.glob("*") if p.suffix.lower() in IMAGE_SUFFIXES)


def label_path_for(image: Path, labels_dir: Path = LABELS_DIR) -> Path:
    return labels_dir / (image.stem + ".txt")


def read_label(path: Path) -> list[tuple[int, float, float, float, float]]:
    """Parse a YOLO label file into (cls, cx, cy, w, h) rows."""
    rows = []
    if not path.exists():
        return rows
    for lineno, line in enumerate(path.read_text(encoding="utf8").splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            raise ValueError(f"{path}:{lineno}: expected 5 values, got {len(parts)}")
        cls = int(float(parts[0]))
        cx, cy, w, h = (float(v) for v in parts[1:])
        rows.append((cls, cx, cy, w, h))
    return rows


def write_label(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "\n".join(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"
                     for cls, cx, cy, w, h in rows)
    path.write_text(body + ("\n" if body else ""), encoding="utf8")


def xyxy_to_yolo(x1, y1, x2, y2, width, height):
    """Pixel corners -> normalised centre/size, clamped to the image."""
    x1, x2 = sorted((max(0.0, float(x1)), min(float(width), float(x2))))
    y1, y2 = sorted((max(0.0, float(y1)), min(float(height), float(y2))))
    return (
        ((x1 + x2) / 2) / width,
        ((y1 + y2) / 2) / height,
        (x2 - x1) / width,
        (y2 - y1) / height,
    )


def yolo_to_xyxy(cx, cy, w, h, width, height):
    return (
        int(round((cx - w / 2) * width)),
        int(round((cy - h / 2) * height)),
        int(round((cx + w / 2) * width)),
        int(round((cy + h / 2) * height)),
    )
