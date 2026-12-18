# Stage 1 — Adaptive signal controller (no camera)

A complete, working adaptive traffic signal for a **four-way junction**. It needs no
Raspberry Pi, no camera, no LEDs and no trained model — vehicle counts come from a text file
you can edit while it runs.

The junction serves **one approach at a time**, in a fixed rotation:

```
north green -> amber -> east green -> amber -> south green -> amber ->
west green -> amber -> (decide north) -> north green ...

When an amber ends, the next approach turns green straight away: there is no all-red pause,
so one approach is always green or amber. (`--all-red 2` adds a 2 s all-red pause after each
amber if you ever want one.)
```

**North is the camera road**: its green time is calculated from the vehicles waiting on it.
**East, south and west get fixed green times** (8 s each by default). Every demand source
below — the counts file, `--counts`, `--random`, or the camera with `--detector` — feeds north.

The point of building this first: the project's risky component is detection, and the
controller is the part that will definitely work. Finishing it now means there is always a
demonstrable system, with vision as a swappable input rather than a blocker.

Formulas and variable definitions: [../ALGORITHM.md](../ALGORITHM.md).
System design: [../ARCHITECTURE.md](../ARCHITECTURE.md).

## Run it

```bash
python stage1/run.py
```

On first run it creates `stage1/demand.txt` with example counts for north. Edit and save that
file while the controller runs — the next cycle reflects the new numbers.

A real run with 3 cars and 1 truck on north (`--counts "car=3,truck=1"`), default settings:

```
ADAPTIVE TRAFFIC SIGNAL - simulated demand
  north (camera, adaptive): mode=adaptive  min_green=4.0s  max_green=16.0s (derived from a full lane)
  east/south/west (fixed): 8s / 8s / 8s green   amber=3.0s, then the next approach goes green
  saturation flow s=1800 PCU/h  ->  headway h=2.00s/PCU
  amber credit: 2.0s of the 3.0s amber is productive discharge time
  green = clamp(2.0 + 2.00 x S - 2.0, 4.0, 16.0)
  weights (PCU): bicycle=0.5 bus=3.0 car=1.0 motorcycle=0.5 truck=3.0
  smoothing=3.0s  lane capacity C=8.0 PCU  empty<0.5 PCU
  adaptive range: 2.0 to 8.0 PCU   cycle: 40.0-52.0s (33.0s with north skipped)

 t=    0.0  N_GREEN      4.0s  N:G E:R S:R W:R  NORTH GREEN ####   demand unknown (warming up, 3.0s left) -> minimum green
 t=    4.0  N_AMBER      3.0s  N:A E:R S:R W:R  NORTH AMBER ---
 t=    7.0  E_GREEN      8.0s  N:R E:G S:R W:R  EAST  GREEN ========
 t=   15.0  E_AMBER      3.0s  N:R E:A S:R W:R  EAST  AMBER ---
 t=   18.1  S_GREEN      8.0s  N:R E:R S:G W:R  SOUTH GREEN ========
 t=   26.1  S_AMBER      3.0s  N:R E:R S:A W:R  SOUTH AMBER ---
 t=   29.0  W_GREEN      8.0s  N:R E:R S:R W:G  WEST  GREEN ========
 t=   37.1  W_AMBER      3.0s  N:R E:R S:R W:A  WEST  AMBER ---
 t=   40.0  N_GREEN     12.0s  N:G E:R S:R W:R  NORTH GREEN ############   S=6.0 PCU -> 12.0s
 t=   52.0  N_AMBER      3.0s  N:A E:R S:R W:R  NORTH AMBER ---
 t=   55.1  E_GREEN      8.0s  N:R E:G S:R W:R  EAST  GREEN ========
```

(3 cars + 1 truck = 3 + 3 = 6 PCU, so north gets 2.0 + 6 × 2.0 − 2.0 = 12 s of green, and the
cycle is 12 + 36 = 48 s: three 8 s fixed greens plus a 3 s amber after each of the four
approaches. The very first north green is the 4 s minimum because the camera's 3 s
smoothing window has not filled yet at startup; from the second cycle on it follows demand.)

For a quicker demo, `--cross-green 5` gives a 31–43 s cycle. Give one approach its own time
with `--east-green`, `--south-green` or `--west-green`.

## The green time formula

```
h        = 3600 / s              headway from saturation flow    = 2.0 s/PCU
A_usable = amber - 1.0           amber time still discharging    = 2.0 s
G_min    = L + h                 shortest green for one vehicle  = 4.0 s
G_max    = L + C x h - A_usable  displayed green, full lane      = 16.0 s
green    = clamp(L + S x h - A_usable, G_min, G_max)
```

**Only three numbers are free**, and each is citable or measurable: `startup_lost` (2 s,
standard), `saturation_flow` (1800 PCU/h, IRC/HCM practice), and `lane_capacity`
(**measure this** — currently defaulted to 8 PCU). Headway, the amber credit, minimum green and
maximum green are all derived, so nothing is tuned by eye and green saturates at exactly
`S = lane_capacity`.

The `- A_usable` term is effective-green accounting: vehicles keep discharging through most of
amber, so that time is productive and the displayed green is shorter by the same amount.
Omitting it over-allocates green by ~2 s every cycle at no gain in throughput.

| Score | Green | |
| --- | --- | --- |
| 0 | skipped | 16 s cycle |
| 1 | 4.0 s | at minimum |
| 3 | 6.0 s | |
| 6 | 12.0 s | |
| 8 | 16.0 s | lane full, at maximum |
| 10+ | 16.0 s | **oversaturated** — reported, not hidden |

When you know your real lane capacity, pass `--lane-capacity` and everything else follows.

This formula applies to north only; east, south and west are fixed. In a terminal you also
get a live countdown line showing remaining seconds and north's current demand.

## Things worth trying

```bash
python stage1/run.py --random                 # fresh random demand every cycle
python stage1/run.py --random --seed 7        # repeatable random run
python stage1/run.py --counts "car=6"         #  6 PCU -> 12.0 s
python stage1/run.py --counts "car=1"         #  1 PCU -> 4.0 s  (minimum dominates)
python stage1/run.py --counts "car=4,truck=2" # 10 PCU -> 16.0 s, oversaturated
python stage1/run.py --lane-capacity 12       # longer lane -> max green becomes 24 s
python stage1/run.py --mode fixed             # baseline: always 20 s, demand ignored
python stage1/run.py --duration 60            # stop after 60 s
python stage1/run.py --help                   # every parameter
```

Emptying `demand.txt` makes north empty, and north's turn is **skipped** — the rotation goes
straight from west to east and the cycle drops from 40–52 s to 33 s. Contrast `--mode fixed`
with one car on north: adaptive gives north 4 s, fixed gives it 20 s, and the 16 s difference
is wasted green. That contrast is the result stage 2 will measure.

## Driving LEDs straight from the Pi's GPIO

This is the alternative to the ESP32 (next section), for LEDs wired to the Pi itself. Wiring
for the north head, active high:

```
GPIO 17 ──[220Ω]──▶|── red LED    ──┐
GPIO 27 ──[220Ω]──▶|── amber LED  ──┼── GND pin (e.g. physical pin 6)
GPIO 22 ──[220Ω]──▶|── green LED  ──┘
```

The long leg of each LED (anode) goes to the resistor; the short leg (cathode) to the
common ground rail. Pin numbers are **BCM**, which is what gpiozero uses.

Check the wiring first, so a dead LED never looks like a software bug:

```bash
python stage1/led_test.py
```

That lights each lamp alone, then all three, then walks a green→amber→red sequence. If a
lamp stays dark there, it is the wiring or the pin number.

Then run the controller with both outputs, so you keep the terminal view:

```bash
python stage1/run.py --output both --random
```

```bash
--output console        # terminal only (default)
--output gpio           # LEDs only
--output both           # LEDs plus the terminal
--pins red=17,amber=27,green=22        # north head; or bare "17,27,22" in that order
--east-pins / --south-pins / --west-pins  # optional further heads, same format
--active-low            # if wired to 3.3V with the GPIO switching the cathode
```

Defaults are already GPIO 17 / 27 / 22, so `--pins` is only needed if you rewire.

**What you'll see.** The north head shows red while east, south and west are served —
33 s at the defaults — then green for 4–16 s depending on demand, then 3 s of amber. Red
dominating is correct: a real signal head spends most of its cycle red.

Three safety behaviours worth knowing:

- Exactly one lamp is lit at any instant, asserted on every write. If the state machine ever
  produced two, it raises `LampSafetyError` instead of lighting them.
- The LEDs are turned **off and released** on exit, including after Ctrl+C or a crash. Dark is
  the safe state.
- Pins are written only when the aspect changes, not on every tick. Heads going red are
  written first, and each head's old lamp goes off before the new one comes on.

If `gpiozero` will not import, the venv was created without `--system-site-packages`. Recreate
it: `rm -rf venv && python3 -m venv --system-site-packages venv`.

## Driving four heads through the ESP32

With the 12 LEDs on the ESP32 (wiring, firmware and protocol in
[../esp32/README.md](../esp32/README.md)) and the ESP32 plugged into the Pi by USB:

```bash
python3 stage1/esp32_test.py                    # check the link and every lamp first
python3 stage1/run.py --random --output console,esp32
```

Each head shows its own approach: north (adaptive, from the camera), then east, south and
west (fixed), one at a time. The board refuses any state with more than one head green or
amber, flashes amber if the Pi goes quiet for 2 s, and holds all-red for 3 s before
resuming. The controller reconnects by itself if the cable is pulled and plugged back in.

The firmware banner must say `v2 one-at-a-time`. If `run.py` warns about older firmware,
re-upload `esp32/traffic_signal/traffic_signal.ino`.

## Web dashboard

One browser page with everything at once:

```bash
python3 stage1/run.py --detector --output console,esp32,web
```

Then open the printed URL, e.g. `http://192.168.1.42:8080/`, on a phone or laptop.

Why it matters: with the video in one window and the signal state in a terminal, you cannot
see cause and effect at the same time. Watching *camera saw 4 cars → score 4 PCU → north
granted 6 s* in one view is what makes the system verifiable rather than merely plausible.

What the page shows:

| Part | What it tells you |
| --- | --- |
| **Junction** | Top-down view of the crossroad with all four signal heads; the road being served is highlighted with an arrow |
| **Now** | Big countdown for the current interval, which approach is being served, and progress through the interval |
| **North demand** | The camera's smoothed PCU score, LOW/MEDIUM/HIGH band, share of lane capacity, and vehicles by type |
| **North green, last grant** | The green north was given, where it sits between minimum and maximum, and how it was decided (adaptive, at minimum, at maximum, oversaturated, skipped, unknown) |
| **Signal cycle** | The whole cycle as a timeline, durations to scale, with a cursor showing where the signal is now |
| **North demand chart** | The last 3 minutes of demand, with north's green periods shaded and lane capacity marked. Hover (or focus it and use the arrow keys) to read any second |
| **Recent cycles** | The last 8 decisions as a table: demand at grant, green given, outcome |
| **Camera** | The annotated video, only when `--detector` is used |

The header shows whether the page is live, the mode, the ESP32 connection, detector FPS and
uptime. If the controller stops, the page dims and says **Disconnected** instead of freezing
silently. It follows the device's light/dark setting.

The four signal heads are **also burned into the video frame** server-side, so the aspects are
visible in the raw MJPEG stream and any recording of it, not only when the page's JavaScript
runs. Vehicle boxes use the same colours as the page (car blue, truck orange, bus aqua), from
a palette checked for colour-blind readability.

```bash
--output console,esp32,web   # any combination, comma separated
--web-port 8080              # default
--web-host 127.0.0.1         # restrict to the Pi; it is otherwise unauthenticated
--web-fps 8                  # cap on updates published; higher just steals CPU from detection
```

**It works without a camera.** With `--random` or a counts file there is no video, and the
video panel simply stays hidden:

```bash
python3 stage1/run.py --random --output console,web
```

Notes: the page needs `flask` and OpenCV (not torch), and fails with a clear message saying
which is missing. If the port is already taken (another copy running), it says so at startup.
JPEGs are only encoded while a browser is showing the video, so leaving the page enabled costs
nothing when nobody is watching. The page itself is `traffic_signal/dashboard.html`.

## Real demand from the camera

`--detector` replaces the fake demand sources with the actual perception pipeline: camera →
YOLO → per-class counts → weighted score → green time → LEDs. This is the whole point of the
project, and the controller code is unchanged — it just receives counts from a different
`DemandSource`.

This mode is the only one that needs the project venv:

```bash
cd ~/PI-Yolo-Vehicle-V2       # wherever you copied the project
source venv/bin/activate
python3 stage1/run.py --detector --output both
```

### Prove the pipeline before trusting the camera

The detector is accurate on **real** vehicles (~95% on a side-on car) and poor on small
overhead toys until fine-tuned. So validate the bridge with a video of real traffic first:

```bash
python3 stage1/run.py --detector --video traffic.mp4 --output both
```

Detections flow, north's green time changes, LEDs respond. That proves every link end to end
without depending on fine-tuning. With a clip showing one bus, then an empty road, expect:

```
 t=    5.0  N_GREEN      6.0s  N:G E:R S:R W:R  NORTH GREEN ######   S=3.0 PCU -> 6.0s
          detector 5.1 FPS, currently seeing bus=1
 ...
 t=   ...   E_GREEN      8.0s  N:R E:G S:R W:R  EAST  GREEN ========   north empty (S=0.0) -> north skipped
```

A bus scores 3 PCU, so north gets 2.0 + 3 × 2.0 − 2.0 = 6 s. When the clip empties, north's
turn is skipped and the rotation goes straight to east. (Illustrative: the exact times
depend on the clip.)

### What to expect with your toys, before fine-tuning

Near-zero detections, so north reads empty and **north's turn is skipped every cycle** — a
33 s cycle of east, south and west where the north LED never turns green. That is the controller behaving correctly on bad input, not a
bug. Confirm data is flowing with `--conf 0.05`, which picks up noise and makes the signal
twitch, then fix the real problem by fine-tuning (see [../training/README.md](../training/README.md)).

Once your model is trained, nothing changes but a flag:

```bash
python3 stage1/run.py --detector --model ../models/toycars_ncnn_model \
    --det-classes all --conf 0.4 --output both
```

### Options

```bash
--detector                  # camera through YOLO
--video clip.mp4            # a file instead of the camera
--model PATH                # default: the project's NCNN model
--imgsz 320                 # must match the NCNN export size
--conf 0.25                 # detection threshold
--det-classes all           # for a fine-tuned model that knows only its own classes
--weights "truck=1.5"       # add or change PCU weights (e.g. a pickup is light, not a lorry)
--focus 4.0                 # manual focus, dioptres (~25 cm)
--rotate 180                # camera mounted upside down
```

**Only vehicle classes count.** A detected class with no PCU weight is ignored: with
`--det-classes all`, the stock COCO model also reports things like "dining table", "person"
or "chair", and these used to count as 1 PCU each. The console notes each ignored class once.
If your own model has a vehicle class that is not in the weight table (say `van`), give it a
weight with `--weights "van=1.5"`; otherwise it is ignored too.

### Design notes

**The heavy stack is imported lazily.** `--random`, `--counts` and the file source import no
torch, ultralytics, OpenCV or numpy at all — verified — so they still run on bare Raspberry Pi
OS Python with no venv. Only `--detector` pulls in the perception pipeline.

**No tracker in this path.** Demand is an instantaneous count of what is queued, and the
rolling median already smooths it. Tracking would only be needed for per-vehicle waiting time.

**A failing camera does not crash the signal.** If capture or inference dies, `poll()` returns
nothing, the estimator reports `UNKNOWN`, and the controller grants minimum green while logging
the reason. For a traffic signal, failing safe matters more than failing loudly.

## Random demand mode

`--random` draws a fresh queue for north every cycle, which exercises the whole score range
without you editing a file. North's greens from a 360 s run with `--seed 3` at default
settings (other lines omitted):

```
 t=    5.0  N_GREEN      4.0s  ...  S=2.0 PCU -> 4.0s                        <- at minimum
 t=  125.0  N_GREEN     12.0s  ...  S=6.0 PCU -> 12.0s                       <- mid-range
 t=  193.0  N_GREEN     16.0s  ...  S=9.0 PCU -> 16.0s (OVERSATURATED: needs 18.0s, capped at 16.0s)
 t=  265.0  N_GREEN     10.0s  ...  S=5.0 PCU -> 10.0s
```

```bash
--random-max-pcu 10               # largest queue a draw can produce, in PCU
--random-mix "car=7,truck=2,bus=1"  # classes and relative frequency
--seed 3                          # reproducible
```

Two details that make the mode useful rather than merely noisy.

**Draws are budgeted in PCU, not vehicle count.** Drawing "up to 8 vehicles" would be
physically incoherent — eight vehicles that might each be a 3-PCU bus implies 24 PCU crammed
into an 8-PCU lane, and the result sits permanently oversaturated. Budgeting in PCU (default
1.25 × lane capacity) puts the score where it is useful. Measured over 4000 draws: 10% empty,
10% at minimum, **59% in the adaptive range**, 10% at maximum, 10% oversaturated.

**The draw happens when east goes green**, right after north was served, not at the grant.
That gives the new value east, south and west's intervals to fill the smoothing window, so the
score
on screen always matches the green that was awarded. Re-drawing at the grant would leave the
display disagreeing with the countdown.

## Demand file format

```
# comments and blank lines are ignored
car=4, truck=1
```

Also accepts `car 4`, `car: 4`, and one entry per line. Names are lowercased, duplicates are
summed, and an empty file means north is empty.

## Behaviour

| Situation | What happens | Why |
| --- | --- | --- |
| Smoothing window not yet full | Minimum green | Demand is `UNKNOWN`. With a 5 s startup clearance and a 3 s window this rarely fires, but it still guards a slow-starting source |
| Source stops responding | Minimum green | `UNKNOWN` is **not** empty. Skipping on missing data would starve the approach whenever the camera fails |
| North score below 0.5 PCU | North's turn skipped, straight to east | Nothing waiting, so nothing to serve |
| Score exactly 0.5 PCU | Minimum green | Half the observations saw a vehicle — the conservative choice is to serve it |
| Demand rises mid-green | Ignored until next cycle | The granted value is frozen, so the countdown cannot jump |
| Demand vanishes mid-green | Green runs its full length | Amber and clearance are never shortened; the surplus is what stage 2 logs as wasted green |
| Score exceeds lane capacity | Green capped at maximum, cycle flagged **oversaturated** | The queue genuinely cannot clear in one green. Reported and counted rather than hidden |
| Conflicting aspects | `SignalSafetyError`, process stops | A state machine bug must never reach the LEDs |

## Modules

| File | Responsibility |
| --- | --- |
| `traffic_signal/config.py` | Every tunable number, with validation that rejects unsafe timings |
| `traffic_signal/demand.py` | Rolling-window median, weighted PCU score, density band |
| `traffic_signal/statemachine.py` | The rotation (green then amber for N, E, S, W; optional all-red) and north's green-time decision |
| `traffic_signal/outputs.py` | `ConsoleOutput`, `GpioOutput`, `CompositeOutput`, and the safety invariants |
| `traffic_signal/esp32.py` | `SerialEsp32Output` — the four heads on the ESP32 over USB serial |
| `esp32_test.py` | ESP32 link and lamp check, independent of the controller |
| `traffic_signal/webview.py` | `WebOutput` — serves the dashboard, records demand history and recent cycles |
| `traffic_signal/dashboard.html` | The dashboard page itself |
| `led_test.py` | Wiring check, independent of the controller |
| `traffic_signal/sources.py` | `DetectorSource` (camera + YOLO), `ManualSource` (file), `RandomSource` (per cycle), `StaticSource` (fixed) |
| `run.py` | CLI and the control loop |

Three design choices that matter:

**Time is injected.** `tick(now, demand)` never reads the clock, so the entire timing
behaviour can be driven by a synthetic clock and asserted to the millisecond with no
sleeping. Timing bugs in a state machine are miserable to find by watching LEDs.

**Interval boundaries are scheduled from the previous boundary**, not from the current time,
so tick jitter cannot accumulate into drift. Verified against deliberately uneven tick
intervals of 10–300 ms.

**No interval is ever skipped, even if the program stalls.** The state machine moves at most
one interval per tick, and an interval entered late is started from the current time so it
still runs its full length. Without this, a loop stalled for longer than the amber (a slow
camera start, a busy SD card) would jump from green straight to red with no amber shown.

**The safety invariant is checked on every output**, not just in tests: at most one approach
is ever green or amber. The ESP32 enforces the same rule again on its own.

## What comes next

| Stage | Adds | Status |
| --- | --- | --- |
| 3 | `GpioOutput` — the same logic driving breadboard LEDs | **done** |
| 4a | `DetectorSource` — camera demand | **done** |
| 4b | Unified web view: video, counts, signal aspect and countdown in one page | **done** |
| — | **Fine-tune on your own cars** — YOLO26n, mAP50 0.825 on the validation set | **done** |
| 2 | CSV logging of cycles, and the fixed-versus-adaptive comparison | planned |
| 5 | `SerialEsp32Output` — four heads on the ESP32, with heartbeat failsafe | **done** |
| 6 | Measure all four approaches (four signal heads already built) | planned |
