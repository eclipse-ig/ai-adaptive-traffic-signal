"""The signal cycle and the green-time decision.

A four-way junction, one approach green at a time, in a fixed rotation. When
an approach's amber ends, the next approach turns green straight away:

    N_GREEN -> N_AMBER -> E_GREEN -> E_AMBER ->
    S_GREEN -> S_AMBER -> W_GREEN -> W_AMBER -> (grant north) -> N_GREEN ...

An optional all-red pause after each amber (`all_red` > 0) inserts the
X_ALL_RED intervals; it is off by default, and with it off they never occur.

North is the camera-monitored approach: its green time is decided from the
measured demand. East, south and west get fixed green times.

Three deliberate design choices:

1. Time is *injected*. `tick(now, demand)` never reads the clock itself, so the
   whole timing behaviour can be driven by a synthetic clock and asserted to the
   millisecond without sleeping.
2. North's green is decided once, as west's amber (or all-red) ends, and frozen for the
   interval. Recomputing mid-green makes the countdown jump and yields no clean
   number to log.
3. Interval boundaries are scheduled from the previous boundary, not from `now`,
   so tick jitter cannot accumulate into drift.
4. At most ONE interval is entered per tick, and an interval entered late (the
   control loop stalled) is re-based on `now` so it still runs its full length.
   Catching up by jumping several intervals at once would let a stall skip an
   amber entirely, which a real signal must never do.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .config import SignalConfig
from .demand import DemandSample

APPROACHES = ("north", "east", "south", "west")   # rotation order
ADAPTIVE = "north"                                 # the camera's approach
SHORT = {"north": "N", "east": "E", "south": "S", "west": "W"}

# How north's green was decided this cycle
GRANT_KINDS = ("adaptive", "minimum", "maximum", "oversaturated",
               "skipped", "unknown", "fixed")


class Colour(str, Enum):
    RED = "RED"
    AMBER = "AMBER"
    GREEN = "GREEN"


class Stage(str, Enum):
    GREEN = "GREEN"
    AMBER = "AMBER"
    ALL_RED = "ALL_RED"


class Interval(str, Enum):
    N_GREEN = "N_GREEN"
    N_AMBER = "N_AMBER"
    N_ALL_RED = "N_ALL_RED"
    E_GREEN = "E_GREEN"
    E_AMBER = "E_AMBER"
    E_ALL_RED = "E_ALL_RED"
    S_GREEN = "S_GREEN"
    S_AMBER = "S_AMBER"
    S_ALL_RED = "S_ALL_RED"
    W_GREEN = "W_GREEN"
    W_AMBER = "W_AMBER"
    W_ALL_RED = "W_ALL_RED"

    @property
    def approach(self) -> str:
        """The approach this interval belongs to (its own clearance included)."""
        return {"N": "north", "E": "east", "S": "south", "W": "west"}[self.value[0]]

    @property
    def stage(self) -> Stage:
        return Stage(self.value[2:])


SEQUENCE: tuple[Interval, ...] = tuple(Interval)   # declaration order is the cycle


def aspects_for(interval: Interval) -> dict[str, Colour]:
    """What every head shows during `interval`: its own approach green or amber,
    everyone else red. ALL_RED intervals are red everywhere."""
    lit = {Stage.GREEN: Colour.GREEN, Stage.AMBER: Colour.AMBER}.get(interval.stage)
    return {a: (lit if a == interval.approach and lit else Colour.RED)
            for a in APPROACHES}


@dataclass(frozen=True)
class PhaseState:
    """What the signal is showing right now."""

    interval: Interval
    aspects: dict[str, Colour]   # approach -> colour, all four approaches
    remaining: float          # seconds left in this interval
    duration: float           # full length of this interval
    cycle: int                # completed grant decisions
    granted_green: float | None = None   # green awarded to north this cycle
    reason: str = ""          # why that value, for display and logging
    oversaturated: bool = False   # this cycle's queue could not clear
    # outcome of the grant this interval belongs to (only on N_GREEN, or on
    # E_GREEN when north was skipped): one of GRANT_KINDS
    grant_kind: str = ""

    @property
    def elapsed(self) -> float:
        return max(0.0, self.duration - self.remaining)

    @property
    def active(self) -> str | None:
        """The approach showing green or amber, or None during all-red."""
        for approach, colour in self.aspects.items():
            if colour is not Colour.RED:
                return approach
        return None

    def describe(self) -> str:
        """'N:G E:R S:R W:R'"""
        return " ".join(f"{SHORT[a]}:{self.aspects[a].value[0]}" for a in APPROACHES)


@dataclass(frozen=True)
class GreenDecision:
    """The outcome of the green time formula, with why it landed where it did."""

    green: float           # seconds actually granted
    raw: float             # L + S*h - A_usable, before clamping
    score: float
    at_minimum: bool       # raw fell below G_min
    at_maximum: bool       # raw reached G_max (lane exactly full, or beyond)
    oversaturated: bool    # raw exceeded G_max: the queue cannot clear

    def describe(self) -> str:
        note = ""
        if self.oversaturated:
            note = (f" (OVERSATURATED: needs {self.raw:.1f}s, "
                    f"capped at {self.green:.1f}s)")
        elif self.at_maximum:
            note = " (at maximum, lane full)"
        elif self.at_minimum:
            note = " (at minimum)"
        return f"S={self.score:.1f} PCU -> {self.green:.1f}s{note}"


def decide_green(config: SignalConfig, score: float) -> GreenDecision:
    """The main formula:  G = clamp(L + S*h - A_usable, G_min, G_max).

    Green time is the displayed green needed to discharge the measured queue:
    `startup_lost` for the front vehicle to move off, plus `headway` per PCU to
    cross the stop line, minus the part of amber during which vehicles are still
    discharging. That last term is standard effective-green accounting — ignoring
    it over-allocates green by roughly `amber_usable` seconds every cycle.

    Because the same amber credit is applied when deriving `max_green`, green still
    saturates exactly when the lane is full, at S = lane_capacity.

    Raw demand above `max_green` means the queue genuinely cannot clear in one
    cycle. That is oversaturation, and it is reported rather than hidden: "demand
    exceeded capacity in N cycles" is a measurement worth having.
    """
    raw = (config.startup_lost + score * config.headway
           - config.amber_usable)
    green = min(max(raw, config.min_green), config.max_green)
    eps = 1e-9   # float noise: S = C must count as "at maximum", not beyond it
    return GreenDecision(
        green=green,
        raw=raw,
        score=score,
        at_minimum=raw < config.min_green - eps,
        at_maximum=raw >= config.max_green - eps,
        oversaturated=raw > config.max_green + eps,
    )


def green_time(config: SignalConfig, score: float) -> float:
    """Convenience wrapper returning just the granted seconds."""
    return decide_green(config, score).green


class SignalStateMachine:
    """Rotates through the four approaches and grants north its green time."""

    # Lateness up to this is ordinary tick jitter: keep scheduling from the
    # boundary so it never accumulates. Beyond it the loop stalled, and the new
    # interval is re-based on `now` so it is still shown in full.
    LATE_TOLERANCE = 0.5

    def __init__(self, config: SignalConfig, now: float = 0.0) -> None:
        self.config = config
        # Start at the end of the cycle, so the very first tick makes north's
        # grant and the signal goes straight into the rotation. With an all-red
        # pause configured, that pause is shown first instead.
        self._interval = (Interval.W_ALL_RED if config.all_red > 0
                          else Interval.W_AMBER)
        self._start = now
        self._end = now + config.all_red
        self._granted: float | None = None
        self._reason = ""
        # A grant reason describes one specific interval (N_GREEN, or E_GREEN
        # when north was skipped). Remembering which prevents it being reported
        # against later intervals it has nothing to do with.
        self._reason_interval: Interval | None = None
        self._kind = ""
        self._cycle = 0
        self._skipped = 0
        self._oversaturated = False
        self._oversaturated_cycles = 0

    # -- public ------------------------------------------------------------
    @property
    def cycles(self) -> int:
        return self._cycle

    @property
    def skipped_cycles(self) -> int:
        return self._skipped

    @property
    def oversaturated_cycles(self) -> int:
        """Cycles where the measured queue could not clear in one green."""
        return self._oversaturated_cycles

    def tick(self, now: float, demand: DemandSample) -> PhaseState:
        """Advance at most one interval and return the state.

        One step per tick, never a catch-up loop: every interval, amber
        included, is shown at its full length.
        """
        if now >= self._end:
            self._advance(demand, now)
        return self._snapshot(now)

    def next_interval(self, interval: Interval) -> Interval:
        """The interval after `interval` (before north's grant decision).
        All-red intervals are left out entirely when all_red is 0."""
        index = SEQUENCE.index(interval)
        while True:
            index = (index + 1) % len(SEQUENCE)
            candidate = SEQUENCE[index]
            if candidate.stage is not Stage.ALL_RED or self.config.all_red > 0:
                return candidate

    # -- internals ---------------------------------------------------------
    def _duration(self, interval: Interval) -> float:
        if interval.stage is Stage.AMBER:
            return self.config.amber
        if interval.stage is Stage.ALL_RED:
            return self.config.all_red
        return self.config.fixed_green_for(interval.approach)

    def _advance(self, demand: DemandSample, now: float) -> None:
        # Schedule from the boundary, not from `now`, so jitter cannot drift;
        # unless we are badly late, in which case start the interval now so it
        # still runs its full length.
        base = self._end if now - self._end <= self.LATE_TOLERANCE else now
        nxt = self.next_interval(self._interval)
        if nxt is Interval.N_GREEN:
            self._grant(base, demand)
        else:
            self._enter(nxt, self._duration(nxt), base)

    def _grant(self, base: float, demand: DemandSample) -> None:
        """The only adaptive decision in the system: north's green time."""
        cfg = self.config
        self._cycle += 1

        self._oversaturated = False

        if cfg.mode == "fixed":
            self._granted = cfg.fixed_green
            self._enter(Interval.N_GREEN, cfg.fixed_green, base,
                        reason=f"fixed mode -> {cfg.fixed_green:.1f}s",
                        kind="fixed")
            return

        if not demand.known:
            # Unknown is NOT empty. Skipping here would starve the approach
            # whenever the camera fails.
            self._granted = cfg.min_green
            self._enter(Interval.N_GREEN, cfg.min_green, base,
                        reason=f"demand unknown ({demand.reason}) -> minimum green",
                        kind="unknown")
            return

        score = demand.score or 0.0
        if score < cfg.empty_threshold and cfg.skip_when_empty:
            self._skipped += 1
            self._granted = None
            # North never went green, so it needs no amber of its own; west
            # has just finished its amber. Straight to east green is safe.
            self._enter(Interval.E_GREEN, self._duration(Interval.E_GREEN), base,
                        reason=f"north empty (S={score:.1f}) -> north skipped",
                        kind="skipped")
            return

        decision = decide_green(cfg, score)
        self._granted = decision.green
        self._oversaturated = decision.oversaturated
        if decision.oversaturated:
            self._oversaturated_cycles += 1
        if decision.oversaturated:
            kind = "oversaturated"
        elif decision.at_maximum:
            kind = "maximum"
        elif decision.at_minimum:
            kind = "minimum"
        else:
            kind = "adaptive"
        self._enter(Interval.N_GREEN, decision.green, base,
                    reason=decision.describe(), kind=kind)

    def _enter(self, interval: Interval, duration: float, start: float,
               reason: str | None = None, kind: str = "") -> None:
        self._interval = interval
        self._start = start
        self._end = start + duration
        if reason is not None:
            self._reason = reason
            self._kind = kind
            self._reason_interval = interval

    def _snapshot(self, now: float) -> PhaseState:
        granted = self._granted if self._interval is Interval.N_GREEN else None
        own = self._interval is self._reason_interval
        reason = self._reason if own else ""
        return PhaseState(
            interval=self._interval,
            aspects=aspects_for(self._interval),
            remaining=max(0.0, self._end - now),
            duration=self._end - self._start,
            cycle=self._cycle,
            granted_green=granted,
            reason=reason,
            oversaturated=(self._oversaturated
                           and self._interval is Interval.N_GREEN),
            grant_kind=self._kind if own else "",
        )
