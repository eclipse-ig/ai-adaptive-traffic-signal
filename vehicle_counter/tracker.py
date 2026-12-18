"""A small IoU tracker.

Purpose is modest: give each vehicle a stable ID so the overlay can report a
cumulative "total seen" alongside the live per-frame counts, without pulling in
extra dependencies or CPU cost. Greedy IoU matching is plenty for toy vehicles
on a table or a slow-moving scene.

Matching is allowed across classes (same-class pairs are preferred). Detectors
often flicker a toy between "car" and "truck"; matching only within a class
gave the vehicle a new ID on every flip and counted it again in "total seen".
Each track keeps a tally of the labels it has been given and is counted under
the most frequent one.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from .detector import Detection


def iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Track:
    track_id: int
    label: str
    box: tuple[int, int, int, int]
    hits: int = 1
    missed: int = 0
    counted: bool = False
    labels: Counter = field(default_factory=Counter)

    def __post_init__(self) -> None:
        if not self.labels:
            self.labels[self.label] += 1

    def observe(self, label: str) -> None:
        """Record this frame's label; the track's label is the majority."""
        self.labels[label] += 1
        self.label = self.labels.most_common(1)[0][0]


# Same-class pairs win ties against a class flip of similar overlap.
_SAME_CLASS_BONUS = 0.05


class IouTracker:
    def __init__(
        self,
        iou_threshold: float = 0.3,
        max_missed: int = 15,
        min_hits: int = 3,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self.min_hits = min_hits
        self._tracks: dict[int, Track] = {}
        self._next_id = 1
        self.cumulative: Counter[str] = Counter()

    @property
    def total_seen(self) -> int:
        return sum(self.cumulative.values())

    def reset(self) -> None:
        self._tracks.clear()
        self.cumulative.clear()
        self._next_id = 1

    def update(self, detections: list[Detection]) -> list[Detection]:
        """Attach track IDs in place and refresh the cumulative counters."""
        unmatched_tracks = set(self._tracks)
        matched_pairs: list[tuple[int, Detection]] = []

        # Score every (track, detection) pair, then take the best matches
        # first. O(n*m) with n, m <= max_det, so cost is negligible.
        candidates = []
        for tid, track in self._tracks.items():
            for idx, det in enumerate(detections):
                overlap = iou(track.box, det.box)
                if overlap < self.iou_threshold:
                    continue
                bonus = _SAME_CLASS_BONUS if det.label == track.label else 0.0
                candidates.append((overlap + bonus, tid, idx))
        candidates.sort(reverse=True)

        used_dets: set[int] = set()
        for _score, tid, idx in candidates:
            if tid not in unmatched_tracks or idx in used_dets:
                continue
            unmatched_tracks.discard(tid)
            used_dets.add(idx)
            matched_pairs.append((tid, detections[idx]))

        for tid, det in matched_pairs:
            track = self._tracks[tid]
            track.box = det.box
            track.hits += 1
            track.missed = 0
            track.observe(det.label)
            det.track_id = tid
            self._maybe_count(track)

        for idx, det in enumerate(detections):
            if idx in used_dets:
                continue
            track = Track(self._next_id, det.label, det.box)
            self._tracks[self._next_id] = track
            det.track_id = self._next_id
            self._next_id += 1
            self._maybe_count(track)

        for tid in unmatched_tracks:
            track = self._tracks[tid]
            track.missed += 1
            if track.missed > self.max_missed:
                del self._tracks[tid]

        return detections

    def _maybe_count(self, track: Track) -> None:
        if not track.counted and track.hits >= self.min_hits:
            track.counted = True
            self.cumulative[track.label] += 1
