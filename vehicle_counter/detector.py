"""YOLO wrapper that returns plain vehicle detections."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import FALLBACK_MODEL, PROJECT_ROOT


@dataclass
class Detection:
    x1: int
    y1: int
    x2: int
    y2: int
    conf: float
    label: str
    cls_id: int
    track_id: int | None = None

    @property
    def box(self) -> tuple[int, int, int, int]:
        return (self.x1, self.y1, self.x2, self.y2)


def resolve_model_path(model: str) -> str:
    """Accept absolute paths, project-relative paths, or bare model names."""
    candidate = Path(model)
    if candidate.exists():
        return str(candidate)

    project_candidate = PROJECT_ROOT / model
    if project_candidate.exists():
        return str(project_candidate)

    # A bare name such as "yolo26n.pt" is fine, ultralytics downloads it.
    if not candidate.suffix and "ncnn" in candidate.name:
        print(
            f"[model] {model} not found. Falling back to {FALLBACK_MODEL} "
            "(PyTorch, noticeably slower). Run setup.sh to build the NCNN model."
        )
        return FALLBACK_MODEL
    return model


class VehicleDetector:
    """Thin, allocation-light adapter over ultralytics YOLO."""

    def __init__(
        self,
        model: str,
        imgsz: int = 320,
        conf: float = 0.35,
        iou: float = 0.45,
        classes: tuple[str, ...] = (),
        max_det: int = 50,
    ) -> None:
        from ultralytics import YOLO  # imported lazily; it is a heavy import

        self.path = resolve_model_path(model)
        self.model = YOLO(self.path, task="detect")
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.max_det = max_det

        raw_names = self.model.names or {}
        self.names: dict[int, str] = {int(k): str(v) for k, v in raw_names.items()}
        self.class_ids = self._resolve_class_ids(classes)

    def _resolve_class_ids(self, wanted: tuple[str, ...]) -> list[int] | None:
        if not wanted:
            return None
        lookup = {name.lower(): idx for idx, name in self.names.items()}
        ids = [lookup[name] for name in wanted if name in lookup]
        missing = [name for name in wanted if name not in lookup]
        if missing:
            print(f"[model] classes not in this model, ignored: {', '.join(missing)}")
        if not ids:
            print("[model] no requested class matched, keeping every class instead")
            return None
        return sorted(set(ids))

    @property
    def backend(self) -> str:
        """Which runtime is actually executing the model. Drives the speed warning."""
        path = self.path.lower()
        if "_ncnn_model" in path:
            return "NCNN"
        if path.endswith(".onnx"):
            return "ONNX"
        if path.endswith((".pt", ".pth")):
            return "PyTorch"
        return "unknown"

    @property
    def class_labels(self) -> list[str]:
        if self.class_ids is None:
            return sorted(self.names.values())
        return [self.names[i] for i in self.class_ids]

    def detect(self, frame: np.ndarray) -> list[Detection]:
        results = self.model.predict(
            frame,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            classes=self.class_ids,
            max_det=self.max_det,
            verbose=False,
        )
        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        h, w = frame.shape[:2]
        xyxy = np.asarray(boxes.xyxy, dtype=float)
        confs = np.asarray(boxes.conf, dtype=float).reshape(-1)
        cls_ids = np.asarray(boxes.cls, dtype=int).reshape(-1)

        detections: list[Detection] = []
        for (x1, y1, x2, y2), score, cls_id in zip(xyxy, confs, cls_ids):
            detections.append(
                Detection(
                    x1=int(max(0, min(w - 1, x1))),
                    y1=int(max(0, min(h - 1, y1))),
                    x2=int(max(0, min(w - 1, x2))),
                    y2=int(max(0, min(h - 1, y2))),
                    conf=float(score),
                    label=self.names.get(int(cls_id), str(int(cls_id))),
                    cls_id=int(cls_id),
                )
            )
        return detections

    def warmup(self, size: tuple[int, int]) -> None:
        """First inference includes graph setup; do it before the FPS counter starts."""
        blank = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        self.detect(blank)
