#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-}"
if [ -z "$PYTHON_BIN" ]; then
  if command -v python3.12 >/dev/null 2>&1; then
    PYTHON_BIN="python3.12"
  elif command -v python3.11 >/dev/null 2>&1; then
    PYTHON_BIN="python3.11"
  else
    PYTHON_BIN="python3"
  fi
fi

"$PYTHON_BIN" -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip wheel setuptools
python -m pip install -r requirements.txt

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "ffmpeg is not installed."
  echo "Install it with:"
  echo "  sudo apt update && sudo apt install -y ffmpeg"
fi

if [ ! -d vendor/piper ]; then
  mkdir -p vendor
  git clone https://github.com/rhasspy/piper.git vendor/piper
fi

if [ -d vendor/piper/src/python_run ]; then
  python -m pip install -e vendor/piper/src/python_run
fi

echo
echo "Environment ready."
echo "Activate with:"
echo "  source \"$ROOT_DIR/.venv/bin/activate\""
echo
echo "Python used for this venv: $PYTHON_BIN"
echo
echo "Note:"
echo "  Piper runtime support was installed when available."
echo "  Piper training support is NOT auto-installed here because the legacy training package currently depends on"
echo "  piper-phonemize, which is not available from PyPI in this environment."
echo "  Use this venv for dataset prep and manifest editing."
echo "  Then use a dedicated training environment or container for the actual Piper fine-tune/export step."
