# AI-Based Smart Adaptive Traffic Signal

A working miniature four-way junction whose signal timing adapts to the traffic actually waiting.
A **Raspberry Pi 4** watches the north approach through a camera, counts and classifies the vehicles
with a **fine-tuned YOLO26n** model, turns them into a passenger-car-unit (PCU) demand, and computes how
long north's green should be. An **ESP32** drives the twelve signal LEDs and enforces safety on its own.

Capstone project, B.E. Mechatronics, Thapar Institute of Engineering & Technology, Patiala (2025–26).

## Live demo

<p align="center">
  <a href="docs/demo/live_demo.mp4"><img src="docs/images/demo_preview.gif" width="640" alt="Live demo: three cars detected on the north approach (3.0 PCU); after west's amber, north turns green for 6 s"></a>
</p>

Three cars on the north approach are detected and weighted to **3.0 PCU**. When west's amber ends,
north turns green for **6 s** (2 s per PCU). **[Watch the full 78-second demo (MP4)](docs/demo/live_demo.mp4)**:
cars are added and removed, and north's green follows the queue every cycle.

<p align="center">
  <img src="docs/images/prototype.jpg" width="420" alt="The finished prototype: 100 cm junction, four signal poles, camera and Raspberry Pi, toy cars queued">
  <img src="docs/images/final_trial.jpg" width="100%" alt="Final trial: the camera view with detections, the measured demand and the four signal states">
</p>

## Highlights

| | |
| --- | --- |
| **Adaptive green time** | North's green follows the measured queue: 4 cars give 4.0 PCU and an 8 s green; adding a truck gives 7.0 PCU and 14 s. |
| **Fine-tuned detector** | YOLO26n fine-tuned on 94 photos (426 vehicles) from the prototype's own camera: **mAP50 0.825**, **88.8%** of validation vehicles found with the correct class. The pretrained model found **none**. |
| **Runs on the edge** | NCNN export at 320 px: 5.0–5.5 FPS for the detector alone on the Pi 4's CPU, 2.9 FPS with the full system running. |
| **Safe by design** | One approach at a time, checked on the Pi *and* on the ESP32; the ESP32 falls back to flashing amber within 2 s if the Pi stops talking. |
| **Validated first** | MATLAB/Simulink simulation of the controller, and a Routh–Hurwitz proof that the queue control loop is stable for every positive gain. |

## How it works

![System architecture](docs/images/architecture.png)

1. **Detect.** The Camera Module 3 is fixed 12 cm above the road, 35 cm from the first queued car. YOLO26n
   (NCNN, 320 px) detects and classifies each vehicle; a small IoU tracker keeps labels stable.
2. **Estimate demand.** Counts are smoothed with a 3 s rolling median per class and weighted into PCU
   (car 1, bus 3, truck 3, motorcycle 0.5, bicycle 0.5), following Indian Roads Congress practice.
   Unknown demand (camera fault, start-up) is never treated as "empty".
3. **Decide the green.** North's green is the time needed to discharge the measured queue:

   ```
   G_N = clamp(L + S·h − A_u, G_min, G_max) = clamp(2.0 + 2.0·S − 2.0, 4, 16) seconds
   ```

   with startup lost time L = 2 s, headway h = 3600 / 1800 = 2 s/PCU, usable amber A_u = 2 s and
   lane capacity C = 8 PCU. An empty north approach is skipped.
4. **Rotate.** North (adaptive), then east, south and west (8 s each), each followed by a 3 s amber.
   Amber hands straight over to the next green, as at real Indian junctions:

   ![Signal cycle](docs/images/signal_cycle.png)

5. **Actuate safely.** The Pi sends one line per change, e.g. `SET N=G E=R S=R W=R`, over USB serial
   (115200 baud) and repeats it every 0.5 s as a heartbeat. The ESP32 firmware refuses any state with two
   approaches on green or amber, switches lamps so two are never lit together, flashes amber after 2 s of
   silence, and holds all red for 3 s before resuming.

## Results

| Metric (validation set, 20 photos, 98 vehicles) | Value |
| --- | --- |
| mAP50 (all / car / truck) | 0.825 / 0.932 / 0.717 |
| mAP50-95 | 0.728 |
| Precision / recall | 0.808 / 0.780 |
| Vehicles found with the correct class | 87 of 98 (88.8%) |
| Detection rate on the Pi 4 | 5.0–5.5 FPS detector alone · 2.9 FPS full system |
| Cycle length | 40–52 s (33 s when north is empty) |

<p align="center">
  <img src="docs/images/detector_results.png" width="100%" alt="Confusion matrix and predictions on the validation photographs">
</p>

The detector pretrained on full-size vehicles (COCO) saw the miniature junction as a *dining table*
and missed all four cars, which is why the model was fine-tuned on images from the fixed camera position:

<p align="center"><img src="docs/images/pretrained_failure.png" width="460" alt="Pretrained detector reporting a dining table instead of the cars"></p>

### Live dashboard

The Pi serves a browser dashboard with the junction, a countdown, north's demand in PCU, the last green
decision, the cycle timeline and a three-minute demand history.

<p align="center"><img src="docs/images/dashboard.jpg" width="720" alt="Live web dashboard during a camera trial"></p>

## Hardware

| Part | Use |
| --- | --- |
| Raspberry Pi 4 Model B (4 GB) in a cooled case | detection, demand, signal decisions, dashboard |
| Raspberry Pi Camera Module 3 | vision sensor (manual focus at 2.5 dioptres) |
| ESP32-WROOM-32 DevKit | drives the LEDs, independent safety checks, failsafe |
| 12 × 5 mm LEDs + 12 × 220 Ω resistors on a soldered perfboard | four red-amber-green signal heads |
| 100 cm × 100 cm cardboard–thermocol–cardboard base | junction model, 30 cm roads (two 15 cm lanes), 1:64 toy vehicles |

Prototype electronics cost about ₹16,800.

<p align="center">
  <img src="docs/images/controller_board.jpg" width="250" alt="ESP32 and resistors on the perfboard">
  <img src="docs/images/signal_poles.jpg" width="250" alt="Hand-made signal poles">
  <img src="docs/images/camera_mount.jpg" width="250" alt="Camera Module 3 on its mount above the Raspberry Pi">
</p>

## Repository layout

```
stage1/              adaptive signal controller: demand, state machine, ESP32 link, web dashboard (run.py)
esp32/               ESP32 firmware (Arduino C++): four signal heads, interlock, heartbeat failsafe
vehicle_counter/     camera, YOLO detector, IoU tracker, overlay and video stream
training/            data capture, YOLO-World auto-labelling, label review, dataset checks, fine-tuning
training/dataset/    the 94 labelled training and validation photos
models/              the fine-tuned model, exported to NCNN for the Pi
runs/detect/toycars/ training curves, confusion matrices and metrics
docs/images/         photos and diagrams used in this README
ARCHITECTURE.md      full system design and decisions
ALGORITHM.md         the green-time calculation, variable by variable
SETUP.md             detailed Raspberry Pi set-up and troubleshooting
```

## Run it

On a Raspberry Pi 4 with 64-bit Raspberry Pi OS and the camera connected (full instructions in
[SETUP.md](SETUP.md) and [stage1/README.md](stage1/README.md)):

```bash
./setup.sh                                   # CPU-only PyTorch, Ultralytics, Flask, NCNN export

# no camera or ESP32 needed: the controller with random demand, printed to the console
python3 stage1/run.py --random

# the full system: camera + fine-tuned model -> ESP32 signal heads + browser dashboard
python3 stage1/run.py --detector --model models/toycars_ncnn_model --det-classes all \
    --conf 0.4 --output console,esp32,web
```

Flash `esp32/traffic_signal/traffic_signal.ino` from the Arduino IDE first; see [esp32/README.md](esp32/README.md).

## Tech stack

Python · Ultralytics YOLO26n · NCNN · OpenCV · picamera2 · Flask · ESP32 (Arduino C++) ·
MATLAB / Simulink · YOLO-World (auto-labelling) · labelImg

## Team

Group 49, Department of Mechanical Engineering, TIET Patiala: Parth Kanwar, Guranshdeep Singh,
Lakshit Mehta, Khushboo and Anjum.
Guided by Dr. Tarun Kumar Bera, Dr. Madhup Kumar Mittal, Dr. Jay Prakash Tripathi and Dr. Prabhat Chand Yadav.

**My role (Guranshdeep Singh):** developed the three design concepts, the system layout and the overall
architecture; developed the system model and the adaptive timing and control logic; built the YOLO-based
vehicle detection and counting, the signal-control software and the YOLO–controller integration.

## Future work

Emergency-vehicle priority (camera, siren and RFID detection, designed but not yet built), measuring
all four approaches, and logging cycles to compare adaptive and fixed-time control quantitatively.
