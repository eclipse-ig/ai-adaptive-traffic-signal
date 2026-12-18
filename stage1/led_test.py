#!/usr/bin/env python3
"""Check the LED wiring before blaming the controller.

Lights each lamp on its own, then walks a signal sequence. If a lamp stays dark
here, it is the wiring or the pin number, not the software.

    python stage1/led_test.py
    python stage1/led_test.py --pins red=17,amber=27,green=22
    python stage1/led_test.py --active-low
"""

from __future__ import annotations

import argparse
import time

from run import parse_pins
from traffic_signal.outputs import HEAD_LAMPS, gpiozero_lamp


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pins", default="red=17,amber=27,green=22")
    p.add_argument("--active-low", action="store_true")
    p.add_argument("--hold", type=float, default=1.0,
                   help="seconds to hold each lamp")
    p.add_argument("--cycles", type=int, default=2,
                   help="how many signal sequences to run")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    try:
        pins = parse_pins(args.pins)
    except ValueError as exc:
        print(f"[error] {exc}")
        return 2

    print("LED WIRING TEST")
    for lamp in HEAD_LAMPS:
        print(f"  {lamp:<6} GPIO {pins[lamp]}")
    print(f"  active {'low' if args.active_low else 'high'}")
    print("\nExpected wiring (active high):")
    print("  GPIO pin -> 220R resistor -> LED anode (long leg)")
    print("  LED cathode (short leg) -> any GND pin\n")

    try:
        lamps = {name: gpiozero_lamp(pins[name], not args.active_low)
                 for name in HEAD_LAMPS}
    except RuntimeError as exc:
        print(f"[error] {exc}")
        return 2

    def all_off() -> None:
        for led in lamps.values():
            led.off()

    try:
        print("Each lamp on its own:")
        for name in HEAD_LAMPS:
            all_off()
            lamps[name].on()
            print(f"  {name:<6} GPIO {pins[name]:<3} should be lit now")
            time.sleep(args.hold)
        all_off()

        print("\nAll three together (check none are swapped):")
        for led in lamps.values():
            led.on()
        time.sleep(args.hold)
        all_off()

        for cycle in range(1, args.cycles + 1):
            print(f"\nSignal sequence {cycle}/{args.cycles}:")
            for name, seconds in (("green", 3.0), ("amber", 1.5), ("red", 3.0)):
                all_off()
                lamps[name].on()
                print(f"  {name.upper():<6} {seconds:.1f}s")
                time.sleep(seconds)
        all_off()
        print("\nAll lamps behaved? Then run the controller:")
        print("  python run.py --output both --random")
        return 0
    except KeyboardInterrupt:
        print("\ninterrupted")
        return 0
    finally:
        for led in lamps.values():
            for method in ("off", "close"):
                try:
                    getattr(led, method)()
                except Exception:
                    pass


if __name__ == "__main__":
    raise SystemExit(main())
