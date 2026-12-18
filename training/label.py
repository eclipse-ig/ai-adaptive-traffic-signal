#!/usr/bin/env python3
"""Step 3 helper: open labelImg on this project's photos, ready to use.

    py -3.12 training/label.py

Why not just run labelImg? Two reasons:

1. labelImg 1.8.6 (the current release) crashes on Python 3.10 and newer the
   moment you move the mouse over a photo, scroll, or zoom: it hands decimal
   coordinates to Qt functions that newer Python refuses to convert silently
   ("arguments did not match any overloaded call"). This launcher rounds them
   to whole pixels before labelImg calls Qt. Nothing installed is modified.
2. It opens the right folders: photos from training/data/images, class names
   from training/classes.txt, and labels saved to training/data/labels.

In labelImg: check the format button on the left says YOLO (Ctrl+Y toggles it),
W draws a box, D / A go to the next / previous photo, Ctrl+S saves. Turn on
View > Auto Save mode so moving to the next photo saves automatically.
"""

from __future__ import annotations

import sys

from common import CLASSES_FILE, IMAGES_DIR, LABELS_DIR  # noqa: E402


def _whole(value):
    return int(round(value)) if isinstance(value, float) else value


def _patch(cls, name: str) -> None:
    """Make cls.name accept floats where Qt wants ints."""
    original = getattr(cls, name)

    def patched(self, *args):
        return original(self, *(_whole(a) for a in args))

    patched.__name__ = name
    setattr(cls, name, patched)


def patch_qt_for_labelimg() -> None:
    from PyQt5.QtGui import QPainter
    from PyQt5.QtWidgets import QAbstractSlider, QSpinBox

    for name in ("drawLine", "drawRect", "drawText", "drawEllipse", "drawPoint"):
        _patch(QPainter, name)
    _patch(QAbstractSlider, "setValue")   # scroll bars: scrolling and zooming
    _patch(QSpinBox, "setValue")          # the zoom box


def sync_class_list() -> bool:
    """labelImg reads YOLO labels through a classes.txt in the LABELS folder
    and crashes with FileNotFoundError if it is missing (autolabel.py does not
    write one). Create it from training/classes.txt. If one exists but lists
    the classes in a different order, stop: labelImg would save every box
    with the wrong class id."""
    wanted = [line.strip() for line in CLASSES_FILE.read_text(encoding="utf8").splitlines()
              if line.strip() and not line.strip().startswith("#")]
    tool_file = LABELS_DIR / "classes.txt"
    if not tool_file.exists():
        tool_file.write_text("\n".join(wanted) + "\n", encoding="utf8")
        print(f"[label] wrote {tool_file.name} into the labels folder (labelImg needs it)")
        return True
    have = [line.strip() for line in tool_file.read_text(encoding="utf8").splitlines()
            if line.strip()]
    shared = min(len(have), len(wanted))
    if have[:shared] != wanted[:shared]:
        print(f"[error] {tool_file} lists {have}, but training/classes.txt lists {wanted}.")
        print("        labelImg would give your boxes the wrong class. Make them match")
        print("        (usually: delete the one in the labels folder and run this again).")
        return False
    if len(have) < len(wanted):
        tool_file.write_text("\n".join(wanted) + "\n", encoding="utf8")
        print(f"[label] added new classes to {tool_file.name}: {wanted[len(have):]}")
    return True


def main() -> int:
    try:
        patch_qt_for_labelimg()
        from labelImg.labelImg import main as labelimg_main
    except ImportError as exc:
        print(f"[error] labelImg is not installed for this Python ({exc}).")
        print("        Install it with:  py -3.12 -m pip install labelImg")
        return 2

    if not IMAGES_DIR.is_dir() or not any(IMAGES_DIR.iterdir()):
        print(f"[error] no photos in {IMAGES_DIR}. Copy them from the Pi first.")
        return 2
    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    if not sync_class_list():
        return 2

    print(f"[label] photos  {IMAGES_DIR}")
    print(f"[label] classes {CLASSES_FILE}")
    print(f"[label] saving  {LABELS_DIR}  (check the format button says YOLO)")
    print("[label] W = draw box, D/A = next/previous photo, Ctrl+S = save")
    sys.argv = ["labelImg", str(IMAGES_DIR), str(CLASSES_FILE), str(LABELS_DIR)]
    return labelimg_main()


if __name__ == "__main__":
    raise SystemExit(main())
