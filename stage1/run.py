#!/usr/bin/env python3
"""Stage 1 entry point: the adaptive signal controller, no camera required.

A four-way junction served one approach at a time: north (the camera's road,
green time from its vehicle count), then east, south and west (fixed greens).
Every demand source below feeds north.

    python stage1/run.py                          # counts from demand.txt
    python stage1/run.py --counts "car=6,bus=1"   # fixed counts
    python stage1/run.py --mode fixed             # non-adaptive baseline
    python stage1/run.py --duration 60            # stop after 60s

Edit demand.txt while it runs and the next cycle reflects the new numbers.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from traffic_signal.config import DEFAULT_WEIGHTS, ConfigError, SignalConfig
from traffic_signal.demand import DemandEstimator
from traffic_signal.outputs import (CompositeOutput, ConsoleOutput, GpioOutput,
                                    LampSafetyError, SignalSafetyError,
                                    assert_safe)
from traffic_signal.sources import (DemandSource, DetectorSource, ManualSource,
                                    RandomSource, StaticSource, parse_counts)
from traffic_signal.statemachine import Interval, SignalStateMachine

HERE = Path(__file__).resolve().parent

LAMP_ALIASES = {"yellow": "amber"}
VALID_OUTPUTS = ("console", "gpio", "esp32", "web", "none")


def parse_outputs(text: str) -> set[str]:
    """'console,gpio,web' -> {'console','gpio','web'}. 'both' is legacy shorthand."""
    names = {chunk.strip().lower() for chunk in text.split(",") if chunk.strip()}
    if "both" in names:
        names.discard("both")
        names.update({"console", "gpio"})
    unknown = sorted(names - set(VALID_OUTPUTS))
    if unknown:
        raise ValueError(
            f"unknown output(s): {', '.join(unknown)}. "
            f"Valid: {', '.join(VALID_OUTPUTS)}")
    names.discard("none")
    return names


def _lan_ip() -> str:
    import socket

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


def parse_weights(text: str) -> dict[str, float]:
    """'van=1.5, tractor=4' -> {'van': 1.5, 'tractor': 4.0}."""
    weights: dict[str, float] = {}
    for chunk in text.replace(";", ",").split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        name, sep, value = chunk.partition("=")
        name = name.strip().lower()
        if not sep or not name:
            raise ValueError(f"expected name=value in --weights, got {chunk!r}")
        try:
            weights[name] = float(value)
        except ValueError:
            raise ValueError(f"weight for {name!r} is not a number: {value.strip()!r}")
    return weights


def parse_pins(text: str) -> dict[str, int]:
    """Accept 'red=17,amber=27,green=22' or a bare '17,27,22' in that order."""
    if "=" in text:
        pins = {LAMP_ALIASES.get(k, k): v for k, v in parse_counts(text).items()}
    else:
        numbers = [chunk.strip() for chunk in text.split(",") if chunk.strip()]
        if len(numbers) != 3 or not all(n.isdigit() for n in numbers):
            raise ValueError(
                f"expected three pin numbers in red,amber,green order, got {text!r}")
        pins = dict(zip(("red", "amber", "green"), (int(n) for n in numbers)))

    missing = [lamp for lamp in ("red", "amber", "green") if lamp not in pins]
    if missing:
        raise ValueError(f"{text!r} is missing pins for: {', '.join(missing)}")
    return pins


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="stage1",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    src = p.add_argument_group("demand source")
    src.add_argument("--file", default=str(HERE / "demand.txt"),
                     help="text file holding vehicle counts (created if absent)")
    src.add_argument("--counts", default=None,
                     help='use fixed counts instead of a file, e.g. "car=4,truck=1"')
    src.add_argument("--random", action="store_true",
                     help="draw fresh random counts every cycle, to exercise the "
                          "whole score range including empty and saturated")
    src.add_argument("--random-max-pcu", type=float, default=None,
                     help="largest queue a random draw can produce, in PCU "
                          "(default: 1.25 x lane capacity, so oversaturation "
                          "turns up occasionally)")
    src.add_argument("--random-mix", default="car=7,truck=2,bus=1",
                     help="classes and their relative frequency in random draws; "
                         "car-heavy like real traffic")
    src.add_argument("--seed", type=int, default=None,
                     help="seed the random source for a repeatable run")
    src.add_argument("--emit-hz", type=float, default=5.0,
                     help="observation rate for the fake sources, imitating the detector")

    det = p.add_argument_group("detector (real demand from the camera)")
    det.add_argument("--detector", action="store_true",
                     help="take demand from the camera through YOLO. Needs the "
                          "project venv; the other sources do not")
    det.add_argument("--video", default=None,
                     help="run the detector on a video file instead of the camera, "
                          "which is the easiest way to prove the pipeline works")
    det.add_argument("--model", default=None,
                     help="model path (default: the project's NCNN model)")
    det.add_argument("--imgsz", type=int, default=320)
    det.add_argument("--conf", type=float, default=None,
                     help="detection confidence threshold (default: the "
                          "project's 0.25)")
    det.add_argument("--det-classes", nargs="*", default=None,
                     help="classes to count, or 'all' for a custom model")
    det.add_argument("--width", type=int, default=640)
    det.add_argument("--height", type=int, default=480)
    det.add_argument("--rotate", type=int, choices=(0, 90, 180, 270), default=0)
    det.add_argument("--focus", type=float, default=None,
                     help="manual focus in dioptres, e.g. 4.0 for ~25 cm")

    g = p.add_argument_group("green time")
    g.add_argument("--startup-lost", type=float, default=2.0,
                   help="L: front vehicle reacting and moving off")
    g.add_argument("--saturation-flow", type=float, default=1800.0,
                   help="s: PCU/hour/lane; standard practice is 1800-2000. "
                        "Headway h is derived as 3600/s")
    g.add_argument("--lane-capacity", type=float, default=8.0,
                   help="C: PCU the lane holds bumper to bumper. Also sets "
                        "max_green = L + C*h, so green saturates exactly when "
                        "the lane is full")
    g.add_argument("--min-green", type=float, default=None,
                   help="override the derived G_min = L + h (one vehicle's worth)")
    g.add_argument("--amber-usable", type=float, default=None,
                   help="seconds of amber during which vehicles still discharge; "
                        "credited against the green time. Default: amber - 1.0")
    g.add_argument("--headway", type=float, default=None,
                   help="override the derived h (seconds per PCU)")
    g.add_argument("--max-green", type=float, default=None,
                   help="override the derived G_max; a lower value means a full "
                        "lane cannot clear in one cycle, which is oversaturation")

    i = p.add_argument_group("fixed intervals")
    i.add_argument("--amber", type=float, default=3.0)
    i.add_argument("--all-red", type=float, default=0.0,
                   help="optional all-red pause after each amber, in seconds. "
                        "0 (default) = none: the next approach turns green as soon "
                        "as the amber ends")
    i.add_argument("--cross-green", type=float, default=8.0,
                   help="fixed green for each of east, south and west")
    i.add_argument("--east-green", type=float, default=None,
                   help="east's own fixed green (default: --cross-green)")
    i.add_argument("--south-green", type=float, default=None,
                   help="south's own fixed green (default: --cross-green)")
    i.add_argument("--west-green", type=float, default=None,
                   help="west's own fixed green (default: --cross-green)")

    d = p.add_argument_group("demand estimation")
    d.add_argument("--smoothing", type=float, default=3.0,
                   help="W: rolling median window in seconds")
    d.add_argument("--weights", default="",
                   help="add or change PCU weights, e.g. \"van=1.5, truck=1.5\". "
                        "Detected classes with no weight are ignored, so a COCO "
                        "model's 'dining table' or 'person' never counts as traffic")
    d.add_argument("--empty-threshold", type=float, default=0.5,
                   help="below this many PCU the approach counts as empty")
    d.add_argument("--no-skip", action="store_true",
                   help="grant minimum green instead of skipping an empty approach")

    o = p.add_argument_group("output")
    o.add_argument("--output", default="console",
                   help="comma separated: console, gpio, esp32, web, none. "
                        "'both' is accepted as shorthand for console,gpio. "
                        "e.g. --output console,esp32,web")
    o.add_argument("--web-port", type=int, default=8080,
                   help="port for the unified web view")
    o.add_argument("--web-host", default="0.0.0.0")
    o.add_argument("--web-fps", type=float, default=8.0,
                   help="cap on frames published to the browser; encoding above "
                        "this just steals CPU from detection")
    o.add_argument("--pins", default="red=17,amber=27,green=22",
                   help="--output gpio only (LEDs on the Pi itself, not the "
                        "ESP32): BCM pins for the north head. "
                        "Accepts 'red=17,amber=27,green=22' or bare '17,27,22' "
                        "in red,amber,green order ('yellow' works too)")
    for approach in ("east", "south", "west"):
        o.add_argument(f"--{approach}-pins", default=None,
                       help=f"optional {approach} head on the Pi's GPIO, same format")
    o.add_argument("--active-low", action="store_true",
                   help="use if the LEDs are wired to 3.3V with the GPIO "
                        "switching the cathode")

    e = p.add_argument_group("esp32 (four signal heads over USB serial)")
    e.add_argument("--esp32-port", default=None,
                   help="serial port, e.g. /dev/ttyUSB0 (default: auto-detect)")
    e.add_argument("--esp32-baud", type=int, default=115200)

    r = p.add_argument_group("run")
    r.add_argument("--mode", choices=("adaptive", "fixed"), default="adaptive",
                   help="fixed ignores demand entirely: the baseline to compare against")
    r.add_argument("--fixed-green", type=float, default=20.0)
    r.add_argument("--tick-hz", type=float, default=10.0)
    r.add_argument("--duration", type=float, default=0.0,
                   help="stop after this many seconds (0 = run until Ctrl+C)")
    r.add_argument("--no-status", action="store_true",
                   help="omit the live countdown line")
    return p


def config_from_args(args: argparse.Namespace) -> SignalConfig:
    return SignalConfig(
        startup_lost=args.startup_lost,
        saturation_flow=args.saturation_flow,
        lane_capacity=args.lane_capacity,
        headway=args.headway,
        min_green=args.min_green,
        max_green=args.max_green,
        amber_usable=args.amber_usable,
        amber=args.amber,
        all_red=args.all_red,
        cross_green=args.cross_green,
        east_green=args.east_green,
        south_green=args.south_green,
        west_green=args.west_green,
        weights={**DEFAULT_WEIGHTS, **parse_weights(args.weights)},
        smoothing_seconds=args.smoothing,
        empty_threshold=args.empty_threshold,
        skip_when_empty=not args.no_skip,
        mode=args.mode,
        fixed_green=args.fixed_green,
        tick_hz=args.tick_hz,
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        config = config_from_args(args)
    except ValueError as exc:            # ConfigError, or a bad --weights value
        print(f"[error] bad configuration: {exc}")
        return 2

    source: DemandSource
    if args.detector:
        try:
            source = DetectorSource(
                model=args.model, imgsz=args.imgsz, conf=args.conf,
                classes=args.det_classes, video=args.video,
                size=(args.width, args.height), rotate=args.rotate,
                focus=args.focus,
            )
        except (RuntimeError, ValueError) as exc:
            print(f"[error] detector setup failed: {exc}")
            return 2
        origin = f"camera via YOLO{f' on {args.video}' if args.video else ''}"
    elif args.random:
        mix = parse_counts(args.random_mix)
        if not mix:
            print(f"[error] could not parse --random-mix {args.random_mix!r}")
            return 2
        max_pcu = (args.random_max_pcu if args.random_max_pcu is not None
                   else round(config.lane_capacity * 1.25, 2))
        try:
            source = RandomSource(weights=config.weights, mix=mix,
                                  max_pcu=max_pcu, emit_hz=args.emit_hz,
                                  seed=args.seed)
        except ValueError as exc:
            print(f"[error] {exc}")
            return 2
        origin = (f"random, up to {max_pcu} PCU mixed {args.random_mix}, "
                  f"redrawn each cycle"
                  + (f", seed={args.seed}" if args.seed is not None else ""))
    elif args.counts:
        counts = parse_counts(args.counts)
        if not counts:
            print(f"[error] could not parse --counts {args.counts!r}")
            return 2
        source = StaticSource(counts, emit_hz=args.emit_hz)
        origin = f"fixed counts {counts}"
    else:
        source = ManualSource(args.file, emit_hz=args.emit_hz)
        origin = f"{args.file} (edit it while this runs)"

    print("ADAPTIVE TRAFFIC SIGNAL - "
          + ("camera demand" if args.detector else "simulated demand"))
    for line in config.summary():
        print(f"  {line}")
    print(f"  north demand from: {origin}")
    if not args.random and not args.detector and not args.counts:
        # Without this, a first run looks broken: the demand file never changes,
        # so every cycle grants identical green and nothing appears adaptive.
        print("  tip: demand stays constant unless you edit that file. "
              "Use --random for a fresh queue each cycle.")
    print("  Ctrl+C to stop.\n")

    estimator = DemandEstimator(config)
    t0 = time.monotonic()
    machine = SignalStateMachine(config, now=t0)
    try:
        wanted = parse_outputs(args.output)
    except ValueError as exc:
        print(f"[error] {exc}")
        source.close()
        return 2

    console = (ConsoleOutput(show_status=not args.no_status, start_time=t0)
               if "console" in wanted else None)

    gpio = None
    if "gpio" in wanted:
        try:
            heads = {"north": parse_pins(args.pins)}
            for approach in ("east", "south", "west"):
                text = getattr(args, f"{approach}_pins")
                if text:
                    heads[approach] = parse_pins(text)
            gpio = GpioOutput(heads, active_high=not args.active_low)
        except (ValueError, RuntimeError) as exc:
            print(f"[error] GPIO setup failed: {exc}")
            source.close()
            return 2
        for approach, pins in gpio.pin_map.items():
            shown = " ".join(f"{lamp}=GPIO{pin}" for lamp, pin in pins.items())
            print(f"  LEDs {approach}: {shown}"
                  f"{' (active low)' if args.active_low else ''}")

    esp32 = None
    if "esp32" in wanted:
        from traffic_signal.esp32 import Esp32Error, Esp32Link, SerialEsp32Output
        try:
            esp32 = SerialEsp32Output(
                link=Esp32Link(args.esp32_port, args.esp32_baud))
        except Esp32Error as exc:
            print(f"[error] ESP32 setup failed: {exc}")
            if gpio is not None:
                gpio.close()
            source.close()
            return 2
        print(f"  ESP32 on {esp32.link.port}: {esp32.banner}")
        if "one-at-a-time" not in esp32.banner:
            print("  WARNING: this ESP32 has older firmware that allows two "
                  "heads green together.\n           Re-upload "
                  "esp32/traffic_signal/traffic_signal.ino")

    web = None
    if "web" in wanted:
        from traffic_signal.webview import WebOutput

        # Only a detector can supply video; simulated sources get the signal head
        # on a placeholder, which is still a perfectly good way to demo the logic.
        provider = source if hasattr(source, "latest_frame") else None
        try:
            web = WebOutput(config, frame_provider=provider,
                            host=args.web_host, port=args.web_port,
                            publish_hz=args.web_fps,
                            size=(args.width, args.height),
                            source_label=("the camera" if args.detector
                                          else "random draws" if args.random
                                          else "fixed counts" if args.counts
                                          else Path(args.file).name),
                            status_provider=(esp32.status if esp32 else None))
        except (RuntimeError, OSError) as exc:
            print(f"[error] web view failed to start: {exc}")
            for opened in (gpio, esp32):
                if opened is not None:
                    opened.close()
            source.close()
            return 2
        print(f"  web view: http://{_lan_ip()}:{args.web_port}/"
              f"{'' if provider else '  (no video: simulated demand)'}")
        print("  web view is unauthenticated and reachable on your network; "
              "use --web-host 127.0.0.1 to restrict it")

    output = CompositeOutput(console, gpio, esp32, web)
    for message in source.take_messages():   # anything from source construction
        output.note(message)

    period = 1.0 / config.tick_hz
    exit_code = 0
    previous_interval: Interval | None = None

    try:
        while True:
            now = time.monotonic()
            if args.duration and now - t0 >= args.duration:
                break

            observation = source.poll(now)
            if observation is not None:
                estimator.add(observation, now)

            demand = estimator.current(now)
            state = machine.tick(now, demand)
            assert_safe(state)        # even with --output none
            output.apply(state, demand, now)

            # East's green is the cycle boundary the source is told about: north
            # has just been served, and east, south and west's intervals leave
            # plenty of time for a fresh value to fill the smoothing window
            # before north's next grant.
            if state.interval is not previous_interval:
                if state.interval is Interval.E_GREEN:
                    source.resample()
                previous_interval = state.interval

            for message in (source.take_messages() + estimator.take_messages()
                            + output.take_messages()):
                output.note(message)

            time.sleep(max(0.0, period - (time.monotonic() - now)))
    except KeyboardInterrupt:
        pass
    except (SignalSafetyError, LampSafetyError) as exc:
        output.close()          # dark LEDs are the safe state
        print(f"\n[SAFETY] {exc}")
        print("[SAFETY] refusing to continue; this is a bug, not a wiring issue")
        exit_code = 1
    except RuntimeError as exc:
        # Esp32Error lands here: the board refused a command. Not imported at
        # the top, because pyserial is only needed when the ESP32 is in use.
        if type(exc).__name__ != "Esp32Error":
            raise
        output.close()          # sends FLASH: out of service
        print(f"\n[ESP32] {exc}")
        print("[ESP32] stopping; the firmware refused a state the Pi sent")
        exit_code = 1
    finally:
        output.close()
        source.close()

    elapsed = time.monotonic() - t0
    print(f"\n[done] ran {elapsed:.1f}s, {machine.cycles} cycle(s), "
          f"{machine.skipped_cycles} skipped, "
          f"{machine.oversaturated_cycles} oversaturated")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
