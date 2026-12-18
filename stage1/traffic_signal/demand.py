"""Vehicle counts -> smoothed weighted demand score.

    n_c = median of counts[c] over the last W seconds
    S   = sum over classes of  w_c * n_c        (PCU)

Median rather than mean: with one dropped detection out of ~15 samples a mean
shifts noticeably while a median does not move at all.

A score of None means UNKNOWN, which is deliberately distinct from zero. Zero
means "the approach is empty, skip it"; UNKNOWN means "we cannot see", and the
controller must then grant minimum green rather than skipping. A dead camera must
never cause an approach to be starved.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from statistics import median
from typing import Mapping

from .config import SignalConfig

BAND_UNKNOWN = "UNKNOWN"
BAND_LOW = "LOW"
BAND_MEDIUM = "MEDIUM"
BAND_HIGH = "HIGH"


@dataclass(frozen=True)
class DemandSample:
    """Smoothed demand at one instant."""

    counts: dict[str, float] = field(default_factory=dict)
    score: float | None = None          # None == UNKNOWN
    band: str = BAND_UNKNOWN
    capacity_fraction: float | None = None
    sample_count: int = 0
    reason: str = "no data yet"         # why UNKNOWN, when it is

    @property
    def known(self) -> bool:
        return self.score is not None

    def describe(self) -> str:
        if not self.known:
            return f"S=UNKNOWN ({self.reason})"
        parts = " ".join(f"{name}:{self._fmt(n)}"
                         for name, n in sorted(self.counts.items()) if n)
        return f"S={self.score:.1f} PCU {parts or '(empty)'} [{self.band}]"

    @staticmethod
    def _fmt(value: float) -> str:
        return f"{value:g}"


class DemandEstimator:
    """Rolling-window median smoother over per-class vehicle counts."""

    def __init__(self, config: SignalConfig) -> None:
        self.config = config
        self._window: deque[tuple[float, dict[str, int]]] = deque()
        self._first_at: float | None = None    # start of the current run of data
        self._ever_seen = False
        self._unweighted: set[str] = set()
        self._messages: list[str] = []

    # -- input ------------------------------------------------------------
    def add(self, counts: Mapping[str, int], now: float) -> None:
        """Record one observation.

        Call this only when a *new* observation arrives (detection rate), not on
        every control tick — otherwise the same frame is counted repeatedly and
        biases the median.
        """
        # Only classes with a PCU weight are traffic. Anything else the
        # detector reports ("dining table", "person"...) is dropped here, so it
        # neither adds to the score nor shows up as a vehicle on the dashboard.
        snapshot = {}
        for name, value in counts.items():
            name = str(name)
            if self._weight(name) > 0:
                snapshot[name] = int(value)
        # A new run of data starts at the very first sample, and again after a
        # gap long enough to go stale (camera outage). Either way the window
        # must refill before its median means anything, so warm up again;
        # otherwise one frame after an outage would be treated as smoothed.
        if (self._first_at is None or not self._window
                or now - self._window[-1][0] > self.config.stale_after):
            self._window.clear()
            self._first_at = now
        self._ever_seen = True
        self._window.append((now, snapshot))
        self._prune(now)

    def reset(self) -> None:
        self._window.clear()
        self._first_at = None
        self._ever_seen = False

    def _prune(self, now: float) -> None:
        cutoff = now - self.config.smoothing_seconds
        while self._window and self._window[0][0] < cutoff:
            self._window.popleft()

    # -- output -----------------------------------------------------------
    def current(self, now: float) -> DemandSample:
        self._prune(now)

        if not self._window:
            reason = ("observations stopped arriving" if self._ever_seen
                      else "no observations yet")
            return DemandSample(reason=reason)

        newest = self._window[-1][0]
        if now - newest > self.config.stale_after:
            return DemandSample(sample_count=len(self._window),
                                reason=f"last observation {now - newest:.1f}s ago")

        assert self._first_at is not None
        if now - self._first_at < self.config.smoothing_seconds:
            remaining = self.config.smoothing_seconds - (now - self._first_at)
            return DemandSample(sample_count=len(self._window),
                                reason=f"warming up, {remaining:.1f}s left")

        # A class missing from one observation means zero there, not "skip it",
        # otherwise the median is computed over the wrong number of samples.
        names: set[str] = set()
        for _, snapshot in self._window:
            names.update(snapshot)

        smoothed: dict[str, float] = {}
        for name in names:
            smoothed[name] = float(
                median([snapshot.get(name, 0) for _, snapshot in self._window]))

        score = 0.0
        for name, count in smoothed.items():
            score += self._weight(name) * count

        fraction = min(1.0, score / self.config.lane_capacity)
        if fraction < self.config.band_low:
            band = BAND_LOW
        elif fraction > self.config.band_high:
            band = BAND_HIGH
        else:
            band = BAND_MEDIUM

        return DemandSample(counts=smoothed, score=score, band=band,
                            capacity_fraction=fraction,
                            sample_count=len(self._window), reason="")

    def _weight(self, name: str) -> float:
        try:
            return self.config.weights[name]
        except KeyError:
            if name not in self._unweighted:
                self._unweighted.add(name)
                default = self.config.default_weight
                if default > 0:
                    self._messages.append(
                        f"no PCU weight for {name!r}, counting it as {default:g} PCU")
                else:
                    self._messages.append(
                        f"ignoring detected {name!r}: not a vehicle class "
                        f"(give it a weight with --weights \"{name}=1.0\" if it is)")
            return self.config.default_weight

    def take_messages(self) -> list[str]:
        """Notes for the console, drained by the run loop (never printed here,
        so they cannot smear the live countdown line)."""
        pending, self._messages = self._messages, []
        return pending
