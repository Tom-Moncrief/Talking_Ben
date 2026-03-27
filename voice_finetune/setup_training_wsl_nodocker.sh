#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

UV_BIN="${UV_BIN:-$HOME/.local/bin/uv}"
TRAIN_PYTHON="${TRAIN_PYTHON:-$HOME/.local/share/uv/python/cpython-3.10.20-linux-x86_64-gnu/bin/python3.10}"
PHONEMIZE_WHEEL_URL="${PHONEMIZE_WHEEL_URL:-https://github.com/rhasspy/piper-phonemize/releases/download/v1.1.0/piper_phonemize-1.1.0-cp310-cp310-manylinux_2_28_x86_64.whl}"
TRAIN_VENV="${TRAIN_VENV:-$HOME/talking-ben-train310-std}"

if ! command -v "$TRAIN_PYTHON" >/dev/null 2>&1; then
  if [ ! -x "$UV_BIN" ]; then
    echo "Installing uv locally..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
  fi
  echo "Installing standalone Python 3.10 locally..."
  "$UV_BIN" python install 3.10
fi

if [ ! -d "$TRAIN_VENV" ]; then
  "$TRAIN_PYTHON" -m venv "$TRAIN_VENV"
fi

source "$TRAIN_VENV/bin/activate"

python -m ensurepip --upgrade >/dev/null 2>&1 || true
python -m pip install --upgrade pip==24.0 wheel "setuptools<81"
python -m pip install "numpy<2"
python -m pip install "torchmetrics<0.12" six tensorboard
python -m pip install "$PHONEMIZE_WHEEL_URL"

if [ ! -d vendor/piper ]; then
  mkdir -p vendor
  git clone https://github.com/rhasspy/piper.git vendor/piper
fi

pushd vendor/piper/src/python >/dev/null
python -m pip install -e .
./build_monotonic_align.sh
popd >/dev/null

# Upgrade the training stack to a Blackwell-capable PyTorch build after Piper's
# legacy dependencies are installed. Piper pins torch<2, but the old 1.13 build
# does not support this machine's GPU architecture.
python -m pip install --upgrade "torch==2.7.1" --index-url https://download.pytorch.org/whl/cu128

echo
echo "No-Docker Piper training environment is ready."
echo "Activate with:"
echo "  source \"$TRAIN_VENV/bin/activate\""
echo
echo "Verified preprocess command:"
echo "  python scripts/train_piper.py --phoneme-mode text_en --training-dir workspace/training_text_en --base-checkpoint /path/to/base_voice.ckpt --preprocess-only"
echo
echo "Notes:"
echo "  - This route avoids Docker and avoids espeak-ng."
echo "  - It uses simple text phonemes for English, which is good enough to prove the pipeline."
echo "  - Inference remains lightweight after ONNX export."
