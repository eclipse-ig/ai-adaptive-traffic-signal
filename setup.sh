#!/usr/bin/env bash
# One-time setup on Raspberry Pi OS (64-bit, Bookworm or Trixie).
# Safe to re-run: it skips work that is already done.
set -euo pipefail

cd "$(dirname "$0")"
VENV="venv"
MODEL_NAME="${MODEL_NAME:-yolo26n}"
IMGSZ="${IMGSZ:-320}"

say() { printf '\n==> %s\n' "$1"; }

# ---------------------------------------------------------------- sanity checks
if [ "$(uname -m)" != "aarch64" ]; then
  echo "This needs 64-bit Raspberry Pi OS (uname -m should say aarch64)."
  echo "Found: $(uname -m). PyTorch/ultralytics have no 32-bit ARM wheels."
  exit 1
fi

say "System packages"
sudo apt update
# python3-picamera2  libcamera bindings for Camera Module 3 (cannot be pip-installed)
# python3-venv/full  without both, `python3 -m venv` can produce a directory that
#                    has an activate script but no working interpreter
# python3-gpiozero   drives the signal LEDs
# python3-serial     talks to the ESP32 that drives the four signal heads
# libgl1/libglib2.0  what the OpenCV wheel links against
sudo apt install -y python3-picamera2 python3-venv python3-full python3-pip \
                    python3-gpiozero python3-serial libgl1 libglib2.0-0

# ------------------------------------------------------------------ environment
if [ ! -d "$VENV" ]; then
  say "Creating venv (with access to system picamera2)"
  # --system-site-packages is essential: picamera2/libcamera are apt-installed
  # and cannot be pip-installed into an isolated venv.
  python3 -m venv --system-site-packages "$VENV"
fi

say "Python packages"
# shellcheck disable=SC1091
source "$VENV/bin/activate"

# A venv can end up as a husk: activate exists and changes the prompt, but there
# is no working interpreter inside, so pip installs into the system Python and
# fails with externally-managed-environment. Catch that here rather than 200 lines
# of confusing output later.
if ! python - <<'PY'
import sys
raise SystemExit(0 if sys.prefix != sys.base_prefix else 1)
PY
then
  echo
  echo "The venv at $VENV is not functional: python still reports the system prefix."
  echo "Usually a missing python3-venv / python3-full. Fix and rebuild:"
  echo "  sudo apt install -y python3-venv python3-full"
  echo "  deactivate 2>/dev/null; rm -rf $VENV && ./setup.sh"
  exit 1
fi
echo "    venv is live at $(python -c 'import sys; print(sys.prefix)')"

pip install --upgrade pip wheel

# An earlier run (or `pip install ultralytics` by hand) may have dragged in the
# CUDA stack. Clear it out before installing, otherwise it just sits there
# wasting a few GB of SD card.
CUDA_PKGS=$(pip list --format=freeze 2>/dev/null | cut -d= -f1 \
            | grep -E '^(nvidia[-_]|cuda[-_]|triton$)' || true)
if [ -n "$CUDA_PKGS" ]; then
  say "Removing CUDA packages left over from a previous install"
  echo "    $(echo "$CUDA_PKGS" | tr '\n' ' ')"
  # shellcheck disable=SC2086
  pip uninstall -y $CUDA_PKGS
fi

say "Installing CPU-only PyTorch"
# Why the explicit index: since PyTorch 2.11, plain `pip install torch` on
# aarch64 Linux resolves to the CUDA-enabled wheel on PyPI (built for Nvidia
# Grace/GH200 ARM servers) and pulls in cuda_toolkit + nvidia_cudnn, several GB
# that a Pi 4 can never use. The CPU index carries aarch64 wheels and mirrors
# torch's own dependencies, so nothing can fall back to a CUDA build.
# Override with e.g. TORCH_SPEC="torch==2.9.1+cpu torchvision==0.24.1" ./setup.sh
# shellcheck disable=SC2086
pip install --index-url https://download.pytorch.org/whl/cpu \
    ${TORCH_SPEC:-torch torchvision}

say "Installing ultralytics and flask"
# torch already satisfies ultralytics' requirement, so pip should leave it alone.
# Pin it as a hard constraint anyway, so the resolver cannot quietly swap the CPU
# build for a CUDA one from PyPI while working out ultralytics' dependencies.
python - <<'PY' > .pip-constraints.txt
import importlib.metadata as md

for pkg in ("torch", "torchvision"):
    try:
        print(f"{pkg}=={md.version(pkg)}")
    except md.PackageNotFoundError:
        pass
PY
echo "    constraining: $(tr '\n' ' ' < .pip-constraints.txt)"
pip install -c .pip-constraints.txt -r requirements.txt
rm -f .pip-constraints.txt

say "Verifying the install"
if ! python - <<'PY'
import importlib.metadata as md
import sys

import torch

print(f"    torch {torch.__version__}")
print(f"    CUDA build: {torch.version.cuda}")  # None is what we want on a Pi

bad = []
for dist in md.distributions():
    name = str(dist.metadata.get("Name", ""))
    if name.lower().startswith(("nvidia-", "nvidia_", "cuda-", "cuda_")):
        bad.append(name)
bad = sorted(set(bad))

if bad:
    print("    CUDA packages are still installed: " + ", ".join(bad))
    sys.exit(1)
print("    no CUDA packages present, good")
PY
then
  echo
  echo "PyTorch did not import cleanly, or CUDA packages are still installed."
  echo "Wipe the venv and retry:  rm -rf venv && ./setup.sh"
  echo "If torch itself crashed, pin an older build:"
  echo "  rm -rf venv && TORCH_SPEC='torch==2.9.1+cpu torchvision==0.24.1' ./setup.sh"
  exit 1
fi

# ----------------------------------------------------------------------- model
mkdir -p models
NCNN_DIR="models/${MODEL_NAME}_ncnn_model"
if [ -d "$NCNN_DIR" ]; then
  say "NCNN model already present at $NCNN_DIR"
else
  say "Exporting ${MODEL_NAME} to NCNN at imgsz=${IMGSZ} (fastest format on ARM)"
  echo "    This downloads the weights and can take a few minutes on a Pi 4."
  python - "$MODEL_NAME" "$IMGSZ" <<'PY'
import shutil, sys
from pathlib import Path
from ultralytics import YOLO

name, imgsz = sys.argv[1], int(sys.argv[2])
model = YOLO(f"{name}.pt")
out = Path(model.export(format="ncnn", imgsz=imgsz))
dest = Path("models") / out.name
if dest.exists():
    shutil.rmtree(dest)
shutil.move(str(out), str(dest))
print(f"exported -> {dest}")
PY
fi

say "Camera check"
if command -v rpicam-hello >/dev/null 2>&1; then
  rpicam-hello --timeout 2000 --nopreview >/dev/null 2>&1 \
    && echo "    camera responded OK" \
    || echo "    WARNING: rpicam-hello failed. Reseat the ribbon cable and retry."
else
  echo "    rpicam-hello not found, skipping (install with: sudo apt install rpicam-apps)"
fi

say "Done"
cat <<EOF
Run it with:
  ./run.sh
or manually:
  source venv/bin/activate
  python detect.py --view web

Then open http://\$(hostname -I | awk '{print \$1}'):8000/ in a browser.
EOF
