# Architecture — AI-Based Smart Adaptive Traffic Signal (Miniature Prototype)

Reference document for the whole system: what exists, what is planned, why each decision was
made, and what is still undecided.

Status legend: **[BUILT]** working and verified · **[PARTIAL]** exists but incomplete ·
**[PLANNED]** designed, not yet written · **[DEFERRED]** deliberately out of scope for now

---

## 1. Purpose and scope

A working miniature prototype of a traffic signal that allocates green time according to
measured vehicle demand instead of a fixed timer. A camera observes an approach, a CNN
detects and classifies the vehicles present, those counts become a weighted demand score,
and the score determines how long that approach gets green.

**Current scope:** a four-way junction with four physical signal heads (on an ESP32),
served one approach at a time. **North** is camera-monitored and adaptive; **east, south and
west** run fixed greens. A complete cycle can therefore be demonstrated with a single camera,
and further approaches can be made adaptive later by giving them their own demand.

**Scale:** 1:64 die-cast toy vehicles on a table-top layout.

### What is genuinely "AI" here

The perception layer is a fine-tuned convolutional detector — that is the AI component. The
timing logic is a proportional rule with clamps, which is *adaptive* but not *learned*. This
distinction is worth stating plainly in any writeup; conflating the two is the first thing a
reviewer will probe. Reinforcement-learned signal policies exist but require a simulator
such as SUMO to train against and are impractical to validate on physical hardware.

---

## 2. System overview

```
┌─────────────────────────── Raspberry Pi 4 (4 GB) ───────────────────────────┐
│                                                                             │
│   Camera Module 3                                                           │
│        │ CSI                                                                │
│        ▼                                                                    │
│   ┌─────────────────── PERCEPTION  (vehicle_counter/) ────────────────────┐  │
│   │  picamera2 ──► YOLO26n (NCNN) ──► IoU tracker ──► per-class counts   │  │
│   └──────────────────────────────────┬────────────────────────────────────┘  │
│                                      │  {"car": 3, "truck": 1}              │
│                                      ▼                                      │
│   ┌──────────────────── CONTROL  (traffic_signal/) ──────────────────────┐   │
│   │  weighted score ──► median smoothing ──► green time ──► state machine│   │
│   └──────────────────────────────────┬────────────────────────────────────┘  │
│                                      │  PhaseState                          │
│                    ┌─────────────────┼─────────────────┐                    │
│                    ▼                 ▼                 ▼                    │
│              Console/Web         Pi GPIO          USB serial                │
│              (overlay)         (breadboard)            │                    │
└────────────────────────────────────────────────────────┼────────────────────┘
                                                         ▼
                                              ESP32-WROOM-32 ──► 12 LEDs
                                              (with heartbeat failsafe)
```

The single most important structural decision: **perception and control are separate
packages communicating through one small dictionary.** Control never imports the camera or
the model. This means the controller can be built, tested and demonstrated with fake counts
while detection is still being fine-tuned, and it is why the project is not blocked on its
riskiest component.

---

## 3. Hardware

| Component | Specification | Role |
| --- | --- | --- |
| Raspberry Pi 4 Model B | 4 GB RAM | Perception + control, Python |
| microSD | 64 GB, Class 10 | OS and software |
| Power supply | 5.1 V / 3 A USB-C | Pi power |
| Camera Module 3 | IMX708, 12 MP, autofocus | Vehicle detection |
| ESP32 DevKit | ESP32-WROOM-32, 38-pin | LED actuation |
| USB cable | data-capable | Pi ↔ ESP32 link and ESP32 power |
| LEDs | 5 mm diffused, 4 × red / yellow / green | Signal heads (4 approaches) |
| Resistors | 220 Ω | LED current limiting |
| Breadboards | 830-point + 2 × 400-point | Prototyping |
| Jumpers | female-to-male and male-to-male | Pi header → breadboard, board → board |

Access is over **Raspberry Pi Connect** (remote shell always; screen sharing requires the
Wayland desktop, which a Pi 4 supports).

### Electrical notes

At 3.3 V logic with 220 Ω, LEDs draw roughly 5–6 mA — visible indoors but dim; 150 Ω gives
7–9 mA. Raspberry Pi GPIO guidance is 16 mA per pin and roughly 50 mA across all pins, so
driving LEDs from the **ESP32 instead of the Pi removes the current budget concern
entirely**, which is the strongest practical argument for including it. Standard green LEDs
are required — high-brightness emerald types can have a 3.0–3.4 V forward voltage and will
barely light from a 3.3 V pin at any resistance.

### Items added during the build

The camera now sits on a **rigid mount**, because a fine-tuned model is bound to its viewpoint,
so the camera must be fixed and repeatable. The Pi is in a case with a **fan and heatsink**,
because sustained inference throttles a Pi 4, which appears as the detection rate quietly
sagging. A **desk lamp** for consistent lighting is still recommended: lighting affects
accuracy more than most parts on the list.

---

## 4. Software stack and key decisions

| Choice | Rationale |
| --- | --- |
| **YOLO26n, NCNN export** | NCNN is the fastest export format on ARM. Measured: NCNN ≈ 5 FPS at 320 px on this Pi 4, versus 0.7 FPS for the same model as PyTorch. |
| **imgsz 320** | 640 px costs roughly 4× the compute for no measurable accuracy gain on this scene. |
| **picamera2 / libcamera** | The only supported path for Camera Module 3. Cannot be pip-installed, so the venv is created with `--system-site-packages`. |
| **CPU-only PyTorch from the PyTorch CPU index** | Since PyTorch 2.11, plain `pip install torch` on aarch64 resolves to a **CUDA-enabled** wheel and drags in several GB of Nvidia libraries a Pi cannot use. `setup.sh` pins the CPU index before anything requests torch, and constrains the version so the resolver cannot swap it back. |
| **MJPEG in a browser, not an OpenCV window** | Pi Connect screen sharing repaints the whole desktop; shipping JPEGs is far lighter. Also lets a phone or laptop act as the display. |
| **Flask** | Small, adequate for one MJPEG stream and a stats endpoint. |
| **gpiozero** for GPIO (planned) | Current recommendation on Raspberry Pi OS, already installed system-wide, and visible inside the venv thanks to `--system-site-packages`. |

Pinned in `requirements.txt`: `ultralytics==8.4.103`, `flask==3.1.0`. Torch and torchvision
are deliberately **not** listed there — see the CUDA note above.

---

## 5. Perception layer — `vehicle_counter/` **[BUILT]**

### Modules

| Module | Responsibility |
| --- | --- |
| `config.py` | `AppConfig` dataclass and the CLI. Single source of defaults. |
| `camera.py` | `PiCameraSource` (picamera2) and `OpenCVSource` (file/USB). Threaded, keeps only the newest frame. |
| `detector.py` | `VehicleDetector` wrapping ultralytics; returns plain `Detection` objects. Reports its backend (NCNN / PyTorch / ONNX). |
| `tracker.py` | `IouTracker` — greedy per-class IoU matching, stable IDs, cumulative unique counts. No external dependencies. |
| `overlay.py` | Bounding boxes and the count panel. Labels reposition to avoid being hidden by the panel. |
| `webview.py` | `StreamBroker` plus Flask MJPEG stream, `/stats` JSON, and the HTML page. |
| `main.py` | Wires the pipeline together; owns the threading model. |

Entry points: `detect.py` (run it), `diagnose.py` (find out why detection is failing).

### Threading model

```
capture thread   ── keeps only the newest frame (older frames discarded)
detect thread    ── runs inference on the newest frame, as fast as the CPU allows
main thread      ── draws the last known boxes on the newest frame, publishes output
```

Three threads rather than one loop because inference is far slower than capture on a Pi 4.
Decoupling them keeps the video smooth at camera rate while detections refresh at whatever
the CPU manages. Boxes lag inference by one cycle, which is invisible for slow-moving or
stationary vehicles.

Output work is capped by `--stream-fps` (default 12). Drawing and JPEG-encoding 40 frames a
second for a 5 FPS detector is wasted effort that competes with inference for the same four
cores.

### Measured performance

| Configuration | Rate |
| --- | --- |
| YOLO26n NCNN, 320 px, Pi 4 | ~5.0–5.5 FPS |
| YOLO26n PyTorch `.pt`, 320 px, Pi 4 | ~0.7 FPS |
| Reference: NCNN, 640 px, Pi 5 (Ultralytics) | 67 ms/frame |

A PyTorch fallback now prints an unmissable startup banner, because a silently slow backend
looks identical to a broken one.

**For this application, accuracy matters far more than frame rate.** Queue lengths change
over seconds. 1–2 FPS is entirely adequate, which means CPU budget can be traded for a
larger model or input size if accuracy demands it.

---

## 6. Detection findings — why fine-tuning is required **[measured]**

This is the most expensive knowledge in the project, recorded so it is not rediscovered.

A COCO-pretrained model's success on die-cast toys depends almost entirely on **apparent
size and viewing angle**, not on whether the object is a toy:

| Scene | Car size in frame | Angle | Best score |
| --- | --- | --- | --- |
| One car, plain dark background | ~46% of frame | low, side-on | **95%** |
| Pile of die-cast models | 10–15% each | mixed | **56–62%** |
| Three cars on a light table | 8–13% each | from above | **nothing** |

On the actual prototype scene, with the confidence floor dropped to 0.02 and all 80 COCO
classes enabled:

```
imgsz 320  ->  best "car"  2.6%
imgsz 480  ->  best "car"  3.5%
imgsz 640  ->  best "car"  4.8%
Reported instead: cell phone ×3, dining table, refrigerator
```

Those scores are noise. **Three cell phones for three cars is the important detail:** the
model localises the objects correctly and only assigns the wrong class. COCO taught it scene
context — a small glossy palm-sized object lying flat on a table is overwhelmingly a phone —
and an overhead view of a toy car is outside anything it was trained on.

Consequences:

- Threshold tuning and larger input sizes are dead ends here.
- Fine-tuning is **required**, not optional, for the overhead view the project needs.
- Because localisation already works, only the classification needs retraining. That
  converges quickly and with few images.
- Default `conf` was lowered from 0.35 to **0.25** to reflect how low toys score generally.

An open-vocabulary model solves the labelling problem: **YOLO-World** prompted with "toy
car" and "toy truck" found all three cars in the same overhead photo where YOLO26n found
nothing (72.8%, 59.6%, 40.0%). Too heavy for the Pi, but it only has to run once, on a
laptop, to produce draft labels.

---

## 7. Training subsystem — `training/` **[BUILT]**

Four stages, each independently checkable.

| Stage | Script | Runs on | Output |
| --- | --- | --- | --- |
| 1. Collect | `capture.py` | Pi | ~250 photos, duplicates skipped |
| 2. Pre-label | `autolabel.py` | laptop | Draft YOLO `.txt` labels via YOLO-World |
| 3. Validate | `check_dataset.py` | laptop | Label validation + preview grid |
| 4. Train | `train.py` | laptop / Colab | Fine-tuned model, exported to NCNN |

Configuration lives in `classes.txt` (names; **line order defines class ids**) and
`prompts.txt` (text prompts per class for auto-labelling).

Design points worth preserving:

- `capture.py` **refuses to save near-identical frames**, comparing each candidate against
  the last saved one. Without this, an unattended session produces hundreds of identical
  photos that teach the model nothing.
- `autolabel.py` performs **class-agnostic NMS**, because one object routinely matches
  several prompts — the same car came back as both "toy truck" 59.6% and "toy car" 37.7%.
  Unmerged duplicates actively harm training.
- `check_dataset.py` exists because bad labels are worse than fewer labels. It validates
  class ids, coordinate ranges, degenerate and out-of-bounds boxes, orphan files and class
  balance, then renders a grid for visual confirmation.
- Auto-labels are a **draft**. Observed behaviour includes sedans labelled `truck`.

**`classes.txt` must be treated as append-only.** Appending a class leaves existing label
files valid; inserting or reordering invalidates every label file.

---

## 8. Control layer — `traffic_signal/` **[BUILT]**

Currently located at [`stage1/traffic_signal/`](../stage1/README.md). It will be promoted to
the project root when stage 2 extends it, rather than copied per stage.

```
traffic_signal/
├── __init__.py
├── config.py          [BUILT]    timings, PCU weights, thresholds, validation
├── demand.py          [BUILT]    counts -> weighted score -> smoothed sample
├── statemachine.py    [BUILT]    intervals, transitions, the grant decision
├── outputs.py         [BUILT]    SignalOutput: Console | Gpio | SerialEsp32
├── sources.py         [BUILT]    DemandSource: Manual | Static | Detector
├── esp32.py           [BUILT]    USB serial link to the ESP32, heartbeat and reconnection
├── webview.py         [BUILT]    browser dashboard: video, junction, demand, cycle history
├── trace.py           [PLANNED]  CSV logging for cycles and samples (stage 2)
└── run.py             [BUILT]    CLI and the control loop
```

Orchestration lives in `run.py` rather than a separate `controller.py` — the loop is six
lines, and a module wrapping it would add indirection without adding structure.

### 8.1 Signal cycle

One approach at a time, in a fixed rotation. Each approach gets green, then amber, and the
moment its amber ends the next approach turns green. There is no all-red pause: in normal
running exactly one approach is always green or amber, and the other three are red.

| Interval | Duration | N | E | S | W |
| --- | --- | --- | --- | --- | --- |
| `N_GREEN` | computed, 4–16 s | green | red | red | red |
| `N_AMBER` | 3 s | amber | red | red | red |
| `E_GREEN` | 8 s fixed | red | green | red | red |
| `E_AMBER` | 3 s | red | amber | red | red |
| `S_GREEN` | 8 s fixed | red | red | green | red |
| `S_AMBER` | 3 s | red | red | amber | red |
| `W_GREEN` | 8 s fixed | red | red | red | green |
| `W_AMBER` | 3 s | red | red | red | amber |

Cycle length is $G_N + 3 G_{fixed} + 4A = G_N + 36$ at the defaults, so 40 s at minimum
green and 52 s at maximum. An empty north approach skips `N_GREEN` and `N_AMBER`, giving a
33 s cycle. East, south and west can each be given their own fixed green (`--east-green`,
`--south-green`, `--west-green`).

An all-red pause after each amber is available as an option (`--all-red 2` inserts a 2 s
`X_ALL_RED` interval after every amber, adding $4R$ to the cycle) but is off by default.

The ESP32's own 3 s all-red after a fault or reconnection is separate: it is a recovery
step on the board, not part of the cycle.

Three rules that are easy to get wrong:

1. **Demand is sampled once, on entry to `N_GREEN`, and held.** Recomputing during the
   interval makes the countdown jump and looks broken.
2. **Skip-when-empty is decided before granting, not after.** If the score is zero at the
   end of `W_AMBER`, go straight to `E_GREEN`. A green already granted cannot be shortened
   without still serving its amber.
3. **Time is injected, not read.** `tick(now, demand)` takes the timestamp as a parameter so
   the entire timing logic can be tested against a synthetic clock, asserting exact interval
   sequences and durations without a single `sleep()`.

### 8.2 Safety invariant

`outputs.py` asserts on **every** `apply()` that at most one approach shows green or amber
(with one approach served at a time, every pair conflicts), raising rather than lighting the LEDs if the state machine ever
produces such a state. Four lines of code, and it is exactly what distinguishes a
demonstration from something engineered.

Amber is never skipped or shortened for any reason, even if the control loop stalls.

### 8.3 Demand model

```python
@dataclass
class DemandSample:
    counts: dict[str, int]      # median-smoothed, per class
    score: float                # Σ weight × count
    band: str                   # LOW | MEDIUM | HIGH
    capacity_fraction: float
```

Weights are Passenger Car Units, aligned with Indian Roads Congress practice, so the numbers
are citable rather than invented:

| Vehicle | PCU weight |
| --- | --- |
| car | 1.0 |
| bus | 3.0 |
| truck | 3.0 |
| motorcycle | 0.5 |
| bicycle | 0.5 |

This is what makes type classification functional rather than decorative: a bus occupies
more road space and takes longer to clear than a car, so it should earn more green time.

`DemandEstimator` keeps a rolling window (3 s) and takes a **per-class median**, then
computes the score from those medians. Median rather than mean because a single dropped
detection should not move the result at all. At 5 FPS that is roughly 15 samples per window.

Green time uses a **queue-discharge** form in which every constant is either citable or
measured — nothing is tuned by eye:

```
h        = 3600 / s              headway from saturation flow   = 2.0 s/PCU
A_usable = amber - 1.0           amber time still discharging   = 2.0 s
G_min    = L + h                 shortest green for one vehicle = 4.0 s
G_max    = L + C × h - A_usable  displayed green for a full lane = 16.0 s
green    = clamp(L + score × h - A_usable, G_min, G_max)
         = clamp(2.0 + score × 2.0 - 2.0, 4.0, 16.0)
```

| Score (PCU) | Green | |
| --- | --- | --- |
| 0 | phase skipped | |
| 1 | 4.0 s | at minimum |
| 3 | 6.0 s | |
| 6 | 12.0 s | |
| 8 | 16.0 s | lane full, at maximum |
| 10+ | 16.0 s | **oversaturated** |

The `- A_usable` term is effective-green accounting: vehicles keep discharging through most of
amber, so that time is productive and the displayed green can be shorter by the same amount.
Omitting it over-allocates green by ~2 s every cycle.

The claim this supports is that green time equals the time physically required to discharge
the measured queue: `startup_lost` is the front vehicle moving off, `headway` the time each
PCU takes to cross the stop line, derived from saturation flow. Because `max_green` is derived
as `L + C·h`, green saturates at exactly `score = lane_capacity` — the algorithm stops
responding to demand precisely when the lane is full, which is the only defensible place to
stop.

`lane_capacity` also serves as the denominator for the display band: below 25% LOW,
25–60% MEDIUM, above 60% HIGH.

Demand above `max_green`'s worth is flagged as **oversaturated** rather than silently
clamped, and counted per session. "Demand exceeded capacity in 3 of 14 cycles" is a
measurement, not a failure.

> Full derivation, variable reference, edge cases and tuning guide:
> **[ALGORITHM.md](ALGORITHM.md)** — that document is authoritative for the green time
> calculation.

### 8.4 The two interfaces

```python
class DemandSource(Protocol):
    def counts(self) -> dict[str, int] | None:   # {"car": 3, "truck": 1}
        ...

class SignalOutput(Protocol):
    def apply(self, state: PhaseState) -> None: ...
    def close(self) -> None: ...
```

| Implementation | Purpose |
| --- | --- |
| `DetectorSource` | **[BUILT]** Wraps the existing YOLO pipeline. Imported lazily, so the fake sources need no venv. No tracker: demand is an instantaneous count, and the median smooths it |
| `ManualSource` | Re-reads a small text file each tick — lets the controller be finished and demonstrated before fine-tuning is done |
| `SimulatedSource` | Synthetic arrivals, drains the queue during green so throughput is measurable and edge cases are repeatable |
| `ConsoleOutput` | Prints transitions, draws signal state onto the video frame |
| `GpioOutput` | Breadboard LEDs via gpiozero |
| `SerialEsp32Output` | **[BUILT]** Four heads on the ESP32: line protocol plus heartbeat; the firmware re-checks the one-at-a-time rule itself |

Nothing in the controller knows which implementation is active. Swapping console for LEDs,
or real detections for a text file, is one CLI flag.

### 8.5 ESP32 link

A deliberately dumb, hand-testable line protocol (for example `SET 0 GREEN\n`) so it can be
exercised from a serial monitor with no Pi involved.

**The ESP32 must fail safe.** The Pi sends a heartbeat; if it stops for a couple of seconds —
crash, unplugged cable, killed process — the ESP32 reverts to all-red or flashing amber. It
must never latch green. This is how real controllers behave and it is an obvious question
for any reviewer.

The ESP32 is **functionally optional** — the Pi has enough GPIO for 12 LEDs. It earns its
place by isolating the Pi from wiring faults and taking the LED current off the Pi's budget.

### 8.6 Measurement and logging

`cycles.csv`, one row per cycle:

```
cycle, timestamp, score_at_grant, counts_at_grant, green_awarded,
vehicles_cleared, wasted_green_s, delay_vehicle_seconds
```

- `wasted_green_s` — green seconds with an empty approach
- `delay_vehicle_seconds` — accumulated score × seconds spent red

`samples.csv` is optional and higher-rate, for plotting demand against phase over time.

`--mode fixed` runs a constant green and ignores demand, giving a baseline. Running identical
vehicle arrangements under both modes turns "the light responds to traffic" into a measured
result, which is the difference between a demo and an experiment.

---

## 9. Data contracts

The seams between layers, kept deliberately narrow.

| Boundary | Contract |
| --- | --- |
| Detector → counts | `dict[str, int]`, class name to instantaneous count |
| Counts → controller | `DemandSource.counts()` |
| Controller → output | `PhaseState` (phase, per-approach colours, remaining seconds) |
| Controller → web | `/stats` JSON extended with phase, remaining, score, band |
| Pi → ESP32 | ASCII lines over USB serial, plus heartbeat |

Instantaneous counts are rebuilt from scratch every frame; nothing accumulates. Cumulative
unique totals come from the tracker separately and represent **throughput**, not demand.

---

## 10. Configuration reference

### Perception — current defaults (`vehicle_counter/config.py`)

| Parameter | Default | Note |
| --- | --- | --- |
| `model` | `models/yolo26n_ncnn_model` | Falls back to `yolo26n.pt` with a loud warning |
| `imgsz` | 320 | Must match the NCNN export size |
| `conf` | 0.25 | Below the usual 0.35 because toys score low |
| `iou` | 0.45 | Ignored by NMS-free YOLO26 |
| `classes` | car, truck, bus, motorcycle, bicycle, train | Use `all` for a custom model |
| `max_det` | 50 | |
| resolution | 640 × 480 @ 30 fps | |
| `stream_fps` | 12.0 | Caps drawing and JPEG encoding |
| `track_iou` | 0.3 | |
| `track_max_missed` | 15 frames | **Too short for stationary vehicles — see §11** |
| `track_min_hits` | 3 | Frames before a track counts as a new vehicle |

### Control — current defaults (`stage1/traffic_signal/config.py`)

| Parameter | Value | Note |
| --- | --- | --- |
| `amber` | 3 s | Safety interval — do not scale down |
| `all_red` | 0 s (off) | Optional all-red pause after each amber; with 0 the next approach turns green as soon as the amber ends |
| `cross_green` | 8 s | Fixed green for each of east, south, west (`east_green` etc. override per approach) |
| `startup_lost` | 2.0 s | Front vehicle reacting and moving off |
| `saturation_flow` | 1800 PCU/h | IRC / HCM practice is 1800–2000 |
| `lane_capacity` | 8.0 PCU | **Measure this** from your layout. Sets `max_green` and the display band |
| `headway` | *derived* 2.0 s/PCU | `3600 / saturation_flow` |
| `amber_usable` | *derived* 2.0 s | `amber − 1.0`; amber time vehicles still discharge in |
| `min_green` | *derived* 4.0 s | `startup_lost + headway`; a safety floor, not amber-credited |
| `max_green` | *derived* 16.0 s | `startup_lost + lane_capacity × headway − amber_usable` |
| `smoothing_seconds` | 3.0 | Per-class median window |
| `empty_threshold` | 0.5 PCU | Below this the approach counts as empty |
| `skip_when_empty` | true | |

Green times are compressed for demonstration while **ratios and safety intervals are
preserved** — state this explicitly in any writeup, as it pre-empts the obvious objection.

---

## 11. Known issues and open decisions

### Known issues

| Issue | Impact |
| --- | --- |
| `track_max_missed = 15` (≈3 s at 5 FPS) | A stationary car whose detection *disappears* for longer than this gets a **new ID and its waiting time resets**. Stationary queues need far stickier tracks — the object cannot have moved. (A car whose *label* flickers between car and truck no longer gets a new ID: tracks match across classes and keep the majority label.) |
| Detection unusable on the target view | Blocks the real `DetectorSource`. Fine-tuning is the fix; the controller is designed so this does not block it. |
| Web view is unauthenticated | Binds `0.0.0.0` by default. Use `--host 127.0.0.1` on shared networks. |

### Open decisions

| Decision | Why it matters |
| --- | --- |
| **Final class list, and which toys exist physically** | Only classes with physical examples can be trained. Current photos show two cars and a pickup-like vehicle — no bus. With cars alone, the weighted score degenerates to a plain count. |
| **Lane capacity** (PCU bumper-to-bumper in view) | Currently defaulted to 8.0 PCU. It sets `max_green` *and* the density bands, so it is the one number worth measuring once the layout exists. |
| **Camera mounting height and angle** | Must be **fixed before dataset capture**. A model fine-tuned on a close single-lane view is invalidated by a later move to an overhead four-way view, forcing a full recapture. Set the final geometry first, even while only one approach has vehicles. |
| **Lane layout** | Not blocking: the circuit and controller are independent of it. |

---

## 12. Operational gotchas

Hard-won, all encountered in practice:

- **The CUDA trap.** Plain `pip install torch` (or `ultralytics`) on aarch64 pulls a
  CUDA-enabled wheel with `cuda_toolkit` and `nvidia_cudnn`, several GB the Pi cannot use.
  Install CPU torch from the PyTorch CPU index *first*, then everything else.
- **picamera2 cannot be pip-installed.** The venv must be created with
  `--system-site-packages`, otherwise the libcamera bindings are invisible.
- **NCNN input size is baked in at export.** To change `imgsz`, re-export. Sweeping input
  sizes for comparison requires a `.pt` model.
- **`--classes all` is required for custom models.** The class filter matches COCO names; a
  fine-tuned model knows only its own classes, so filtering would remove everything.
- **A silently slow backend looks like a broken one.** Always check the startup line reads
  `backend: NCNN`.
- **Do not run the live demo over Pi Connect from the internet.** Latency makes a working
  signal look unresponsive. Use the Pi's own display or the LAN.
- **38-pin ESP32 DevKits are too wide for one breadboard.** Straddle two boards.
- **Camera Module 3 ships with a Pi 4-compatible 15-pin cable.** Only buy another if you
  need extra length for an elevated mount. The Pi *5* is what needs an adapter.

---

## 13. Build roadmap

| Stage | Contents | Status |
| --- | --- | --- |
| 0 | Perception pipeline, web view, diagnostics, training tooling | **[BUILT]** |
| 1 | `config` + `demand` + `statemachine` + `ManualSource` + `ConsoleOutput` — a complete adaptive controller driven by a text file, no camera or Pi required. Lives in [`stage1/`](stage1/README.md) | **[BUILT]** |
| 2 | `--mode fixed` baseline **[BUILT]**; `trace.py` CSV logging for a measured comparison | **[PARTIAL]** |
| 3 | `GpioOutput` — the same logic driving breadboard LEDs | **[BUILT]** |
| 4a | `DetectorSource` — camera demand feeding the controller, lazily imported so the other sources stay dependency-free | **[BUILT]** |
| 4b | Unified web view: video, counts, signal aspect and countdown on one page. Self-contained in `stage1`, so it needs flask and OpenCV but not torch | **[BUILT]** |
| 4c | Fine-tune on captured data — YOLO26n on 94 photos (426 vehicles), mAP50 0.825 | **[BUILT]** |
| 5 | `SerialEsp32Output` + ESP32 firmware with heartbeat failsafe — four heads, see [`esp32/`](esp32/README.md) | **[BUILT]** |
| 6 | Measure all four approaches (four signal heads are built; only north is camera-measured) | **[PLANNED]** |
| — | Emergency vehicle preemption (ambulance class + priority branch) | **[DEFERRED]** |

Each stage is independently demonstrable, so there is always something working to show. The
ordering deliberately front-loads the easy, reliable part (control) and isolates the risky
part (detection) behind a swappable interface.

---

## 14. Verification approach

- **State machine:** driven by a synthetic clock, asserting exact interval sequences and
  durations. No sleeping, no watching LEDs to find timing bugs.
- **Safety invariant:** asserted at the output boundary on every state application.
- **Demand model:** unit-tested against known count sequences, including dropped detections,
  to confirm the median smoothing suppresses single-frame noise.
- **Dataset:** `check_dataset.py` must report `[ready]` before any training run.
- **Detection:** `diagnose.py` reports raw scores with all classes enabled, which
  distinguishes "threshold too high" from "the model cannot see this at all".
- **End-to-end:** `SimulatedSource` reproduces surges, saturation and empty-lane cases that
  are tedious and unrepeatable to stage by hand.

---

## 15. Deferred and out of scope

| Item | Reason |
| --- | --- |
| Emergency vehicle preemption | Deferred by choice. Requires an `ambulance` class, a physical toy, and a priority branch with temporal confirmation. `classes.txt` being append-only means adding it later costs nothing. |
| Reinforcement-learned timing policy | Needs a simulator to train against; impractical to validate on hardware at this scale. |
| Pedestrian phases | Not modelled. |
| Measuring all four approaches | The four-way junction and all four signal heads are built; only north is measured by the camera. Stage 6. |
| Vehicle speed or red-light violation detection | Out of scope. |
