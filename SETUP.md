# Setup guide — vehicle detector on Raspberry Pi 4 + Camera Module 3

Live YOLO detection of toy vehicles with the vehicle **type** labelled on each box and a
running **count** panel on screen. Built for a Pi 4 (4 GB) with Camera Module 3, and
viewable in a browser so it stays usable over Raspberry Pi Connect.

This is the perception layer of a miniature **adaptive traffic signal** prototype.
See [ARCHITECTURE.md](ARCHITECTURE.md) for the full system design, hardware, measured results
and roadmap, and [ALGORITHM.md](ALGORITHM.md) for the green-time calculation.

```
┌─────────────────────────┐
│ VEHICLES NOW: 3         │   ● car        2
│                         │   ● truck      1
│   ┌──────┐              │   ─────────────────
│   │ car  │   ┌───────┐  │   TOTAL SEEN: 11
│   └──────┘   │ truck │  │   cam 28 | det 7.4 fps
└─────────────────────────┘
```

## What's inside

| Piece | Choice | Why |
| --- | --- | --- |
| Model | YOLO26n exported to NCNN | NCNN is the fastest export format on ARM CPUs |
| Input size | 320 px (default) | 640 px is ~4x slower on a Pi 4 for little gain on close-up toys |
| Camera | `picamera2` / libcamera | the only supported path for Camera Module 3 |
| Counting | live per-class counts + unique "total seen" via a small IoU tracker | no extra deps |
| Display | MJPEG in the browser, or a local OpenCV window | browser is far lighter over Pi Connect |

Three threads keep it responsive: capture keeps only the newest frame, detection runs
as fast as the CPU allows, and the display draws the latest boxes on the latest frame.
Video stays smooth even when inference is at ~6–8 FPS.

## Requirements

- Raspberry Pi 4 with **64-bit** Raspberry Pi OS (Bookworm or Trixie). Check with
  `uname -m` — it must print `aarch64`. There are no 32-bit ARM PyTorch wheels.
- Camera Module 3 connected to the CSI port (22-pin cable on a Pi 4).
- ~3 GB free on the SD card for PyTorch and the model. If you see pip downloading
  `cuda_toolkit` or `nvidia_cudnn`, stop it — see [CUDA bloat](#the-cuda-trap) below.

## Setup

Copy this folder to the Pi (or `git clone` it), then:

```bash
cd ~/PI-Yolo-Vehicle-V2
chmod +x setup.sh run.sh
./setup.sh
```

`setup.sh` installs `python3-picamera2` via apt, creates `venv` **with
`--system-site-packages`** (required — picamera2 cannot be pip-installed), installs
**CPU-only** PyTorch plus `ultralytics` and `flask`, exports YOLO26n to NCNN at 320 px
into `models/`, and pings the camera with `rpicam-hello`. Expect 10–20 minutes on a
Pi 4, mostly the PyTorch download. It finishes by printing the torch version and
confirming no CUDA packages are installed.

### The CUDA trap

Since PyTorch 2.11, plain `pip install torch` (or `pip install ultralytics`, which pulls
torch) on aarch64 Linux resolves to the **CUDA-enabled** wheel on PyPI. Those wheels
exist for Nvidia Grace/GH200 ARM servers, and they drag in `cuda_toolkit` (2.5 GB+) and
`nvidia_cudnn` (650 MB) — GPU libraries a Pi 4 has no hardware for. `setup.sh` avoids
this by installing torch from `https://download.pytorch.org/whl/cpu` **before** anything
asks for torch, and it purges the CUDA packages if a previous run already installed them.

Already hit it? Nothing is broken, just wasteful. Clean up with:

```bash
cd ~/PI-Yolo-Vehicle-V2       # wherever you copied the project
rm -rf venv                 # start the environment fresh
pip cache purge             # optional, reclaims the downloaded CUDA wheels
./setup.sh
```

If the files travelled through Windows and bash complains about `\r`, strip the line
endings once: `sed -i 's/\r$//' setup.sh run.sh`.

<details>
<summary>Manual setup, if you'd rather not run the script</summary>

```bash
sudo apt update
sudo apt install -y python3-picamera2 python3-venv python3-pip libgl1 libglib2.0-0
python3 -m venv --system-site-packages venv
source venv/bin/activate
pip install --upgrade pip wheel

# CPU-only torch FIRST, from the PyTorch CPU index. Do not skip this line.
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision

pip install -r requirements.txt
mkdir -p models
yolo export model=yolo26n.pt format=ncnn imgsz=320
mv yolo26n_ncnn_model models/
```

That torch line matters. Since PyTorch 2.11, plain `pip install torch` on aarch64
Linux resolves to the **CUDA-enabled** wheel on PyPI (it exists for Nvidia Grace/GH200
ARM servers) and pulls in `cuda_toolkit` and `nvidia_cudnn` — several GB of GPU
libraries a Pi 4 can never use. The CPU index carries aarch64 wheels and mirrors
torch's own dependencies, so nothing can fall back to a CUDA build.
</details>

## Run it

```bash
./run.sh
```

It prints a URL like `http://192.168.1.42:8000/`. Open that on your laptop/phone, or on
the Pi itself at `http://localhost:8000/`. The page shows the annotated video, the number of
vehicles in view, the total seen this session, and bars by vehicle type. (For the full
traffic-signal dashboard, see [stage1/README.md](stage1/README.md#web-dashboard).)

Other views:

```bash
./run.sh --view window     # local OpenCV window on the Pi desktop
./run.sh --view both       # window + browser
./run.sh --view none       # headless, prints counts to the terminal every 2s
```

### Using it with Raspberry Pi Connect

- **Remote shell** works on every Pi: SSH in through Connect, run `./run.sh`, then open
  the printed URL. This is the smoothest option since only JPEGs cross the network.
- **Screen sharing** needs the Wayland desktop (default on 64-bit Bookworm/Trixie
  Desktop) and works on a Pi 4. `--view window` will show up there, but repainting the
  whole desktop over the internet is slow — the browser view is much better.
- Connect screen sharing shares only the primary display, so if you have two monitors
  the window may land on the one you can't see.
- Viewing from outside your LAN? Connect does not tunnel port 8000. Either open the URL
  in the Pi's own Chromium inside a screen-sharing session, or set up your own tunnel.

## Options worth knowing

```bash
./run.sh --conf 0.25              # more sensitive; toys often score lower than real cars
./run.sh --imgsz 480              # more accurate, slower (320 -> 480 roughly halves FPS)
./run.sh --focus 5.0              # manual focus at ~20 cm (dioptres = 1 / metres)
./run.sh --width 1280 --height 720
./run.sh --hflip --vflip          # or --rotate 180 if the camera is mounted upside down
./run.sh --classes car truck bus  # narrow what counts as a vehicle
./run.sh --no-track               # drop the cumulative total, live counts only
./run.sh --record run.mp4         # save the annotated video
./run.sh --source clip.mp4        # test on a video file instead of the camera
./run.sh --help                   # everything
```

Camera Module 3 has autofocus, and it defaults to continuous here. For toys on a table
about 20–30 cm away, `--focus 4.0` (≈25 cm) locks focus and avoids hunting.

## Expected performance on a Pi 4

Ultralytics measured YOLO26n/NCNN at 67 ms per 640 px frame on a Pi 5. A Pi 4 is roughly
2–2.5x slower, and 320 px cuts the pixel count by 4x, so expect **about 6–10 detection
FPS** at the defaults, with video displayed at camera rate. Keep the Pi cool; thermal
throttling shows up as the `det` figure sagging over time. Add `--imgsz 256` if you need
more speed, or use a heatsink/fan.

## About detecting *toy* vehicles

The model is COCO-pretrained, so it knows `car`, `truck`, `bus`, `motorcycle`, `bicycle`,
and `train`. Toy vehicles do trip these classes, but **far less reliably than real ones**,
and how you frame them decides everything. Measured with `yolo26n` at 640×480 on real
die-cast photos:

| Scene | Car size in frame | Angle | Best score |
| --- | --- | --- | --- |
| One car, plain dark background | ~46% of frame | low, side-on | **95%** |
| Pile of die-cast models | 10–15% each | mixed | **56–62%** |
| Three cars on a light table | 8–13% each | from above | **nothing** (read as "bed", "book") |

The pattern: a COCO model wants a vehicle seen roughly the way cars appear in
photographs — in profile, from near its own height, filling a good part of the frame.
Small cars viewed from above fall outside what it was trained on, and it will confidently
call them furniture instead. Practical notes:

- **Camera height is the biggest lever.** Get the lens down near the table so you see the
  car in profile, not its roof. This one change moves scores more than any flag.
- **Fill the frame with one or two cars**, not five small ones. Aim for each car taking
  30–50% of the frame width.
- Plain, high-contrast backgrounds and even lighting help. A dark mat works better than
  patterned wood.
- Distance matters in both directions: overflowing the frame is as bad as being tiny.
  30–40 cm is a good starting point, and Camera Module 3 cannot focus closer than ~10 cm.
- The default `--conf` is 0.25 rather than the usual 0.35 for exactly this reason. Going
  below about 0.15 buys little except false positives.
- Stylised or chunky toys (Duplo-style) may be misclassified between car/truck/bus.

If you need it to work regardless of angle and scale, fine-tuning is the real answer, not
threshold tweaking. See [fine-tuning](#fine-tuning-the-reliable-fix) below — roughly 200
labelled photos of your own cars takes it from unreliable to solid.

### Nothing is being detected?

Stop guessing and run the diagnostic. It grabs one frame, drops the confidence floor to
0.02, enables every COCO class, and prints exactly what the model saw:

```bash
source venv/bin/activate
python diagnose.py                       # uses the Pi camera
python diagnose.py --image shot.jpg      # or an existing photo
```

It reports a sharpness and brightness score for the frame, lists every detection with
its class and score, flags which ones are vehicles, and saves `diagnose_annotated.jpg`.
Two very different outcomes:

- **Vehicles found but scored below 0.35** — framing is fine, your threshold is too
  high. The tool prints the `--conf` value to use.
- **Nothing found, or only non-vehicle classes** — the picture is the problem. Move
  back, add light, check focus with `--focus 4.0` (≈25 cm), and use a plain background.

To test whether a larger inference size helps, use the PyTorch model, since the NCNN
model has its input size baked in at export time:

```bash
python diagnose.py --model yolo26n.pt --imgsz 640
```

If 640 is clearly better, rebuild the NCNN model at that size — but expect roughly a
quarter of the frame rate on a Pi 4:

```bash
rm -rf models && IMGSZ=640 ./setup.sh
./run.sh --imgsz 640
```

### Fine-tuning: the reliable fix

For small die-cast toys the pretrained model is not merely under-confident, it is wrong —
it reports `cell phone` and `bed`. If that is your situation, stop tuning flags and train
on your own cars instead. It is a four-step, one-afternoon job, and the tooling is in
[`training/`](training/README.md):

```bash
python training/capture.py       # on the Pi: collect ~250 photos
python training/autolabel.py     # on your laptop: pre-label them with YOLO-World
python training/check_dataset.py # validate, then fix mistakes in labelImg
python training/train.py         # train + export straight to models/
```

See [training/README.md](training/README.md) for the full walkthrough. Train on a laptop
or Colab, not the Pi, then copy the exported folder over.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| pip downloads `cuda_toolkit` / `nvidia_cudnn` (GBs) | you installed torch without the CPU index — see [The CUDA trap](#the-cuda-trap) |
| `Illegal instruction` when torch imports | pin an older build: `rm -rf venv && TORCH_SPEC='torch==2.9.1+cpu torchvision==0.24.1' ./setup.sh` |
| `externally-managed-environment` from pip | you're outside the venv: `source venv/bin/activate` |
| `picamera2 is not importable` | venv was made without `--system-site-packages`; delete `venv` and re-run `./setup.sh` |
| No frames / `rpicam-hello` fails | reseat the ribbon cable (contacts toward the board), then reboot |
| Colours look inverted | add `--swap-rb` |
| `cannot open a window` | no desktop session available; use the default `--view web` |
| Very low FPS | confirm NCNN is in use (the startup line should show `..._ncnn_model`), lower `--imgsz`, check for throttling with `vcgencmd get_throttled` |
| `DET` around 1 FPS | usually the PyTorch fallback, or a browser open on the Pi itself stealing CPU. View the stream from another device, and lower `--stream-fps` |
| Boxes never appear | run `python diagnose.py`, see [Nothing is being detected?](#nothing-is-being-detected) |
| Port 8000 already taken | the detector now says so at startup; use `--port 8081` |

## Security note

The web view is **unauthenticated** and binds `0.0.0.0` by default, so anyone on your
network can watch the stream. That's convenient on a home LAN and wrong on a shared one.
Use `--host 127.0.0.1` to restrict it to the Pi, and don't port-forward it.

## Project layout

```
detect.py                 launcher
diagnose.py               one-shot detection diagnostic
setup.sh / run.sh         install and start
requirements.txt          pinned Python deps
vehicle_counter/
  config.py               defaults + CLI
  camera.py               picamera2 and OpenCV frame sources
  detector.py             YOLO wrapper -> Detection objects
  tracker.py              IoU tracker for unique counts
  overlay.py              boxes + count panel
  webview.py              MJPEG server
  page.html               the browser page
  main.py                 pipeline
models/                   exported NCNN model (created by setup.sh)
```

## Sources

- [Ultralytics Raspberry Pi guide](https://docs.ultralytics.com/guides/raspberry-pi) —
  NCNN export, picamera2 usage, Pi 5 benchmark figures
- [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26)
- [Raspberry Pi Connect documentation](https://www.raspberrypi.com/documentation/services/connect.html) —
  screen sharing requires a Wayland desktop; remote shell works everywhere
- [Raspberry Pi camera software](https://www.raspberrypi.com/documentation/computers/camera_software.html)

Content from these sources was rephrased for compliance with licensing restrictions.
