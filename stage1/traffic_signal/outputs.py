"""Where signal state goes: the console, real LEDs, or both.

Every output checks the safety invariant before doing anything, so a bug in the
state machine raises instead of showing two conflicting greens.
"""

from __future__ import annotations

import sys
from typing import Mapping, Protocol

from .demand import DemandSample
from .statemachine import APPROACHES, Colour, Interval, PhaseState

ACTIVE = (Colour.GREEN, Colour.AMBER)

# One physical signal head has exactly these three lamps.
HEAD_LAMPS = ("red", "amber", "green")
LAMP_FOR_COLOUR = {
    Colour.RED: "red",
    Colour.AMBER: "amber",
    Colour.GREEN: "green",
}


class SignalSafetyError(RuntimeError):
    """Two conflicting approaches were about to show green or amber together."""


def assert_safe(state: PhaseState) -> None:
    """The invariant: at most one approach is ever non-red.

    With one approach served at a time, every pair of approaches conflicts, so
    a second green or amber anywhere is a bug. A few lines, and it is the
    difference between a demonstration and something engineered.
    """
    missing = [a for a in APPROACHES if a not in state.aspects]
    if missing:
        raise SignalSafetyError(f"no aspect for {', '.join(missing)}")
    active = [a for a in APPROACHES if state.aspects[a] in ACTIVE]
    if len(active) > 1:
        raise SignalSafetyError(
            f"conflicting aspects in {state.interval.value}: {state.describe()}")


class LampSafetyError(RuntimeError):
    """A signal head was about to show more than one lamp at once."""


class SignalOutput(Protocol):
    def apply(self, state: PhaseState, demand: DemandSample,
              now: float) -> None: ...
    def note(self, text: str) -> None: ...
    def close(self) -> None: ...


_SYMBOL = {Colour.RED: "R", Colour.AMBER: "A", Colour.GREEN: "G"}


class ConsoleOutput:
    """Prints a line per transition, plus a live countdown on the current line."""

    def __init__(self, stream=None, show_status: bool = True,
                 start_time: float = 0.0) -> None:
        self._out = stream or sys.stdout
        self._show_status = show_status and getattr(self._out, "isatty", lambda: False)()
        self._last_interval: Interval | None = None
        self._status_width = 0
        self._t0 = start_time

    def apply(self, state: PhaseState, demand: DemandSample, now: float) -> None:
        assert_safe(state)

        if state.interval is not self._last_interval:
            self._clear_status()
            self._print_transition(state, demand, now)
            self._last_interval = state.interval

        self._write_status(state, demand, now)

    def _print_transition(self, state: PhaseState, demand: DemandSample,
                          now: float) -> None:
        bar = self._bar(state)
        line = (f" t={now - self._t0:7.1f}  "
                f"{state.interval.value:<10} {state.duration:5.1f}s  "
                f"{state.describe()}  {bar}")
        # The state machine only reports a reason on the interval it describes.
        if state.reason:
            line += f"   {state.reason}"
        print(line, file=self._out, flush=True)

    @staticmethod
    def _bar(state: PhaseState) -> str:
        approach = state.active
        if approach is None:
            return "ALL RED"
        colour = state.aspects[approach]
        # north's green is the adaptive one, so it gets its own glyph
        fill = ("#" if approach == "north" else "=") \
            if colour is Colour.GREEN else "-"
        return f"{approach.upper():<5} {colour.value:<5} " + fill * int(state.duration)

    def _write_status(self, state: PhaseState, demand: DemandSample,
                      now: float) -> None:
        if not self._show_status:
            return
        text = (f"   {state.interval.value:<10} {state.remaining:4.1f}s left   "
                f"{demand.describe()}   cycle {state.cycle}")
        pad = max(0, self._status_width - len(text))
        self._out.write("\r" + text + " " * pad)
        self._out.flush()
        self._status_width = len(text)

    def note(self, text: str) -> None:
        """Print a message from elsewhere without smearing the countdown line."""
        self._clear_status()
        print(f"          {text}", file=self._out, flush=True)

    def _clear_status(self) -> None:
        if self._show_status and self._status_width:
            self._out.write("\r" + " " * self._status_width + "\r")
            self._status_width = 0

    def close(self) -> None:
        self._clear_status()
        self._out.flush()


def gpiozero_lamp(pin: int, active_high: bool):
    """Default lamp factory: one gpiozero LED per pin."""
    try:
        from gpiozero import LED
    except ImportError as exc:  # pragma: no cover - Pi-only path
        raise RuntimeError(
            "gpiozero is not importable, so the LEDs cannot be driven.\n"
            "On Raspberry Pi OS it is preinstalled; make sure the venv was "
            "created with --system-site-packages:\n"
            "  rm -rf venv && python3 -m venv --system-site-packages venv\n"
            "Off the Pi, run with --output console instead."
        ) from exc
    return LED(pin, active_high=active_high, initial_value=False)


class GpioOutput:
    """Drives real LEDs, one three-lamp head per approach.

    Wiring assumed (active high): GPIO pin -> resistor -> LED anode, LED cathode
    -> a ground pin. Pass active_high=False if you wired the LEDs to 3.3V and
    switch the cathode instead.

    `heads` maps an approach (north/east/south/west) to its three pins. Any
    subset works, e.g. only the north head:

        {"north": {"red": 17, "amber": 27, "green": 22}}
    """

    def __init__(self, heads: Mapping[str, Mapping[str, int]],
                 active_high: bool = True, factory=None) -> None:
        if not heads:
            raise ValueError("GpioOutput needs at least one signal head")
        factory = factory or gpiozero_lamp
        unknown = [a for a in heads if a not in APPROACHES]
        if unknown:
            raise ValueError(f"unknown approach(es): {', '.join(unknown)}")

        used: dict[int, str] = {}
        self._heads: dict[str, dict[str, object]] = {}
        for approach, pins in heads.items():
            missing = [lamp for lamp in HEAD_LAMPS if lamp not in pins]
            if missing:
                raise ValueError(
                    f"head {approach!r} is missing pins for: {', '.join(missing)}")
            for lamp in HEAD_LAMPS:
                pin = int(pins[lamp])
                if pin in used:
                    raise ValueError(
                        f"GPIO {pin} assigned twice ({used[pin]} and "
                        f"{approach}.{lamp})")
                used[pin] = f"{approach}.{lamp}"
            self._heads[approach] = {
                lamp: factory(int(pins[lamp]), active_high) for lamp in HEAD_LAMPS
            }

        self.pin_map = {a: dict(p) for a, p in heads.items()}
        self._last: dict[str, str] = {}

    def apply(self, state: PhaseState, demand: DemandSample, now: float) -> None:
        assert_safe(state)

        # Only touch the pins when the aspect actually changes; this runs at
        # the tick rate and there is no reason to rewrite every pin 10x/s.
        changing = {approach: LAMP_FOR_COLOUR[state.aspects[approach]]
                    for approach in self._heads
                    if self._last.get(approach)
                    != LAMP_FOR_COLOUR[state.aspects[approach]]}

        # Heads going red first, then the one going green/amber; and within a
        # head, lamps off before the new one comes on. So no instant ever shows
        # two lamps on a head, or two approaches active at once.
        order = sorted(changing, key=lambda a: changing[a] != "red")
        for approach in order:
            target = changing[approach]
            lamps = self._heads[approach]
            for lamp, led in lamps.items():
                if lamp != target:
                    led.off()
            lamps[target].on()

            lit = [lamp for lamp, led in lamps.items() if getattr(led, "is_lit", None)]
            if lit and lit != [target]:
                raise LampSafetyError(
                    f"head {approach} shows {lit}, expected only {target!r}")
            self._last[approach] = target

    def note(self, text: str) -> None:
        """Messages are the console's job; LEDs have nothing to say."""

    def close(self) -> None:
        for lamps in self._heads.values():
            for led in lamps.values():
                for method in ("off", "close"):
                    try:
                        getattr(led, method)()
                    except Exception:
                        pass
        self._last.clear()


class CompositeOutput:
    """Fans one signal state out to several outputs, e.g. console plus LEDs."""

    def __init__(self, *outputs) -> None:
        self._outputs = [o for o in outputs if o is not None]

    def apply(self, state: PhaseState, demand: DemandSample, now: float) -> None:
        for output in self._outputs:
            output.apply(state, demand, now)

    def note(self, text: str) -> None:
        for output in self._outputs:
            note = getattr(output, "note", None)
            if callable(note):
                note(text)

    def take_messages(self) -> list[str]:
        """Messages queued by outputs that have something to report (ESP32)."""
        pending: list[str] = []
        for output in self._outputs:
            take = getattr(output, "take_messages", None)
            if callable(take):
                pending.extend(take())
        return pending

    def close(self) -> None:
        # Reverse order, and never let one failure strand the others: the LEDs
        # must be turned off even if the console is already gone.
        for output in reversed(self._outputs):
            try:
                output.close()
            except Exception as exc:
                print(f"[output] error closing {type(output).__name__}: {exc}")
