#!/usr/bin/env bash
# Activate the venv and start the detector. Extra args pass straight through,
# e.g.  ./run.sh --conf 0.25 --view both
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d venv ]; then
  echo "venv missing. Run ./setup.sh first."
  exit 1
fi

# shellcheck disable=SC1091
source venv/bin/activate
exec python detect.py "$@"
