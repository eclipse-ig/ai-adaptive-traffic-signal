#!/usr/bin/env python3
"""Check the ESP32 link and the 12 LEDs before blaming the controller.

    python3 stage1/esp32_test.py                     # auto-detect the port
    python3 stage1/esp32_test.py --port /dev/ttyUSB0

1. Connects and prints the firmware banner (proves flashing + USB + baud).
2. Asks the firmware to walk every lamp: north, east, south, west, each
   red -> amber -> green. A lamp that stays dark is wiring or a pin number.
3. Plays a short signal sequence over the real protocol, with the heartbeat.
4. Stops sending, so you can watch the failsafe kick in: flashing amber
   after about 2 seconds.
"""

from __future__ import annotations

import argparse
import time

from traffic_signal.esp32 import Esp32Error, Esp32Link

def _set(**lamps: str) -> str:
    return "SET " + " ".join(f"{k}={lamps.get(k, 'R')}" for k in "NESW")


# One approach at a time, in the controller's rotation: each amber hands
# straight over to the next approach's green, with no all-red in between.
SEQUENCE = []
for _key, _name in (("N", "north"), ("E", "east"), ("S", "south"), ("W", "west")):
    SEQUENCE += [
        (f"{_name} GREEN", _set(**{_key: "G"}), 2.0),
        (f"{_name} AMBER", _set(**{_key: "A"}), 1.0),
    ]


def wait_for(link: Esp32Link, prefix: str, timeout: float) -> str | None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for reply in link.read_lines():
            print(f"    esp32: {reply}")
            if reply.startswith(prefix):
                return reply
        time.sleep(0.02)
    return None


def hold(link: Esp32Link, command: str, seconds: float) -> None:
    """Keep re-sending, exactly like the controller's heartbeat."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        link.send(command)
        for reply in link.read_lines():
            if reply != "OK":
                print(f"    esp32: {reply}")
        time.sleep(0.5)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", default=None)
    p.add_argument("--baud", type=int, default=115200)
    args = p.parse_args()

    link = Esp32Link(args.port, args.baud)
    try:
        banner = link.connect()
    except Esp32Error as exc:
        print(f"[error] {exc}")
        return 2
    print(f"connected on {link.port}: {banner}\n")
    if "one-at-a-time" not in banner:
        print("[warn] older firmware (allows two heads green together). Re-upload")
        print("       esp32/traffic_signal/traffic_signal.ino before running.\n")

    try:
        print("1. Lamp test - each head red, amber, green in turn:")
        print("   north (13/14/27), east (21/22/23), south (17/18/19), west (26/25/16)")
        link.send("FLASH")              # TEST only runs when not under control
        wait_for(link, "OK", 1.0)
        time.sleep(0.2)
        link.send("TEST")
        if wait_for(link, "OK test done", 10.0) is None:
            print("[error] the lamp test did not finish; is the firmware current?")
            return 1

        print("\n2. Signal sequence over the real protocol:")
        print("   (the board holds all-red for 3 s first, as it does after any fault)")
        hold(link, "SET N=R E=R S=R W=R", 3.5)
        for label, command, seconds in SEQUENCE:
            print(f"   {label:<18} {command}")
            hold(link, command, seconds)

        print("\n3. Going quiet - expect flashing amber within about 2 s:")
        if wait_for(link, "FAILSAFE", 4.0):
            print("\nAll good. Run the controller with:")
            print("  python3 stage1/run.py --random --output console,esp32")
        else:
            print("[warn] no FAILSAFE message; check the firmware version")
        return 0
    except KeyboardInterrupt:
        print("\ninterrupted")
        return 0
    except OSError as exc:
        print(f"[error] serial link failed: {exc}")
        return 1
    finally:
        try:
            link.send("FLASH")
        except Exception:
            pass
        link.close()


if __name__ == "__main__":
    raise SystemExit(main())
