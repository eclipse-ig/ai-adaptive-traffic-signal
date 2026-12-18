"""Controller configuration. Every tunable number lives here.

Symbols in the docstrings match ALGORITHM.md section 1.2.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# PCU weights, aligned with Indian Roads Congress practice so the numbers are
# citable rather than invented. A bus occupies more road space and takes longer
# to clear than a car, so it earns proportionally more green time.
DEFAULT_WEIGHTS: dict[str, float] = {
    "car": 1.0,
    "bus": 3.0,
    "truck": 3.0,
    "motorcycle": 0.5,
    "bicycle": 0.5,
}

MODES = ("adaptive", "fixed")


class ConfigError(ValueError):
    """Raised for a configuration that cannot produce safe timings."""


@dataclass
class SignalConfig:
    """Timings, weights and thresholds for a four-way junction, one approach
    green at a time. North is camera-monitored and adaptive; east, south and
    west get fixed greens."""

    # --- green time formula: G = clamp(L + S*h - A_usable, G_min, G_max) ---
    #
    # Only L, s and C are free parameters, and each is citable or measurable.
    # Everything else is derived, so nothing is tuned by eye:
    #
    #   h         = 3600 / s                  headway from saturation flow
    #   A_usable  = amber - 1.0               amber time vehicles still discharge in
    #   G_min     = L + h                     shortest green that serves one vehicle
    #   G_max     = L + C*h - A_usable        displayed green to clear a full lane
    #
    startup_lost: float = 2.0      # L, seconds: front vehicle reacting, moving off
    saturation_flow: float = 1800.0  # s, PCU/hour/lane; standard practice 1800-2000
    lane_capacity: float = 8.0     # C, PCU the lane holds bumper to bumper

    # These default to None and are filled in by __post_init__. Set them only to
    # deliberately override the derivation.
    headway: float | None = None   # h, seconds per PCU to cross the stop line
    min_green: float | None = None  # G_min, a floor on *displayed* green
    max_green: float | None = None  # G_max, cap it lower for a shorter demo cycle
    #                                (that is oversaturation, which real signals
    #                                also live with)
    amber_usable: float | None = None  # A_usable; see the note in __post_init__

    # --- fixed intervals ---
    amber: float = 3.0             # A, safety interval, never adaptive
    # R, an optional all-red pause after each approach's amber. Off (0) by
    # default: amber ends and the next approach turns green straight away,
    # as on the junctions this models. Set e.g. 2.0 to add a clearance pause.
    all_red: float = 0.0
    # Fixed green for each non-camera approach. east/south/west default to
    # cross_green; set one to give that approach its own value.
    cross_green: float = 8.0
    east_green: float | None = None
    south_green: float | None = None
    west_green: float | None = None

    # --- demand estimation ---
    weights: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_WEIGHTS))
    # Weight for a detected class missing from `weights`. 0 means IGNORE it:
    # with --det-classes all a COCO model also reports "dining table",
    # "person", "chair"..., and those must not count as traffic. A real
    # vehicle class your model knows (e.g. "van") gets a weight via --weights.
    default_weight: float = 0.0
    smoothing_seconds: float = 3.0  # W, rolling median window
    stale_after: float = 2.0       # no sample for this long -> demand UNKNOWN
    band_low: float = 0.25         # tau_L, fraction of lane_capacity
    band_high: float = 0.60        # tau_H
    empty_threshold: float = 0.5   # epsilon, PCU below which the approach is empty

    # --- behaviour ---
    skip_when_empty: bool = True
    mode: str = "adaptive"         # adaptive | fixed
    fixed_green: float = 20.0      # baseline green when mode == "fixed"
    tick_hz: float = 10.0

    def __post_init__(self) -> None:
        if self.saturation_flow <= 0:
            raise ConfigError(
                f"saturation_flow must be > 0, got {self.saturation_flow}")
        if self.lane_capacity <= 0:
            raise ConfigError(
                f"lane_capacity must be > 0, got {self.lane_capacity}")

        if self.headway is None:
            self.headway = 3600.0 / self.saturation_flow

        if self.amber_usable is None:
            # Effective green is not displayed green: vehicles keep discharging
            # through most of the amber interval, so that time is productive and
            # the displayed green can be correspondingly shorter. One second is
            # the conventional allowance for clearance lost time at the end.
            self.amber_usable = max(0.0, self.amber - 1.0)

        if self.min_green is None:
            # The shortest green worth displaying: long enough for the front
            # vehicle to react and one vehicle to cross. Deliberately *not*
            # amber-credited -- this is a perception and safety floor on displayed
            # green, not a discharge calculation.
            self.min_green = self.startup_lost + self.headway

        if self.max_green is None:
            # Displayed green needed to clear a full lane. Because the same amber
            # credit is applied here, green still saturates exactly at S = C.
            self.max_green = (self.startup_lost
                              + self.lane_capacity * self.headway
                              - self.amber_usable)
        for name in ("east_green", "south_green", "west_green"):
            if getattr(self, name) is None:
                setattr(self, name, self.cross_green)
        self.validate()

    def fixed_green_for(self, approach: str) -> float:
        """Green time of a fixed (non-camera) approach."""
        return {"east": self.east_green, "south": self.south_green,
                "west": self.west_green}.get(approach, self.cross_green)

    def validate(self) -> None:
        """Fail loudly on a configuration that cannot produce safe timings."""
        positive = {
            "headway": self.headway,
            "min_green": self.min_green,
            "max_green": self.max_green,
            "amber": self.amber,
            "cross_green": self.cross_green,
            "east_green": self.east_green,
            "south_green": self.south_green,
            "west_green": self.west_green,
            "smoothing_seconds": self.smoothing_seconds,
            "lane_capacity": self.lane_capacity,
            "saturation_flow": self.saturation_flow,
            "fixed_green": self.fixed_green,
            "tick_hz": self.tick_hz,
        }
        for name, value in positive.items():
            if value <= 0:
                raise ConfigError(f"{name} must be > 0, got {value}")

        if self.startup_lost < 0:
            raise ConfigError(f"startup_lost must be >= 0, got {self.startup_lost}")
        if self.all_red < 0:
            raise ConfigError(f"all_red must be >= 0 (0 = no all-red), got {self.all_red}")
        if not 0 <= self.amber_usable <= self.amber:
            raise ConfigError(
                f"amber_usable must be between 0 and amber ({self.amber}), "
                f"got {self.amber_usable}")
        if self.min_green > self.max_green:
            raise ConfigError(
                f"min_green ({self.min_green}) exceeds max_green ({self.max_green})")
        if not 0 <= self.band_low <= self.band_high <= 1:
            raise ConfigError(
                f"require 0 <= band_low <= band_high <= 1, got "
                f"{self.band_low} and {self.band_high}")
        if self.empty_threshold < 0:
            raise ConfigError("empty_threshold must be >= 0")
        if self.mode not in MODES:
            raise ConfigError(f"mode must be one of {MODES}, got {self.mode!r}")
        if any(w < 0 for w in self.weights.values()):
            raise ConfigError("PCU weights must be >= 0")

        # Every interval that is shown must have a positive duration. all_red
        # may be 0, which removes the all-red interval rather than showing it.
        if min(self.amber, self.east_green, self.south_green,
               self.west_green, self.min_green) <= 0:
            raise ConfigError("all intervals must have a positive duration")

    # --- derived, for display and sanity checking ---

    @property
    def fixed_interval_total(self) -> float:
        """Everything in a cycle except north's green: the three fixed greens,
        plus amber (and all-red, if enabled) after each of the four approaches."""
        return (self.east_green + self.south_green + self.west_green
                + 4 * (self.amber + self.all_red))

    @property
    def skipped_cycle_length(self) -> float:
        """Cycle length when north is empty and skipped (no N green or amber)."""
        return self.fixed_interval_total - (self.amber + self.all_red)

    @property
    def saturation_score(self) -> float:
        """Score at which green reaches max_green: S = (G_max + A_usable - L) / h.

        Equals `lane_capacity` whenever max_green is derived rather than capped.
        """
        return (self.max_green + self.amber_usable
                - self.startup_lost) / self.headway

    @property
    def min_effective_score(self) -> float:
        """Score below which min_green dominates: S = (G_min + A_usable - L) / h."""
        return max(0.0, (self.min_green + self.amber_usable
                         - self.startup_lost) / self.headway)

    @property
    def derived_max_green(self) -> float:
        return (self.startup_lost + self.lane_capacity * self.headway
                - self.amber_usable)

    @property
    def max_green_is_derived(self) -> bool:
        """True when max_green equals the full-lane discharge time."""
        return abs(self.max_green - self.derived_max_green) < 1e-9

    def summary(self) -> list[str]:
        weights = " ".join(f"{k}={v}" for k, v in sorted(self.weights.items()))
        derivation = ("derived from a full lane" if self.max_green_is_derived
                      else "capped below the full-lane discharge time")
        return [
            f"north (camera, adaptive): mode={self.mode}  min_green="
            f"{self.min_green}s  max_green={self.max_green:.1f}s ({derivation})",
            f"east/south/west (fixed): {self.east_green:g}s / {self.south_green:g}s"
            f" / {self.west_green:g}s green   amber={self.amber}s, then "
            + (f"{self.all_red:g}s all red, then " if self.all_red > 0 else "")
            + "the next approach goes green",
            f"saturation flow s={self.saturation_flow:.0f} PCU/h  ->  "
            f"headway h={self.headway:.2f}s/PCU",
            f"amber credit: {self.amber_usable:.1f}s of the {self.amber:.1f}s amber "
            f"is productive discharge time",
            f"green = clamp({self.startup_lost} + {self.headway:.2f} x S - "
            f"{self.amber_usable:.1f}, {self.min_green:.1f}, {self.max_green:.1f})",
            f"weights (PCU): {weights}",
            f"smoothing={self.smoothing_seconds}s  lane capacity C="
            f"{self.lane_capacity} PCU  empty<{self.empty_threshold} PCU",
            f"adaptive range: {self.min_effective_score:.1f} to "
            f"{self.saturation_score:.1f} PCU   cycle: "
            f"{self.min_green + self.fixed_interval_total:.1f}-"
            f"{self.max_green + self.fixed_interval_total:.1f}s "
            f"({self.skipped_cycle_length:.1f}s with north skipped)",
        ]
