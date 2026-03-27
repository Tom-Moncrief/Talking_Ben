#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TTS_DIR="${ROOT_DIR}/tts"
PIPER_DIR="${TTS_DIR}/piper"
VOICE_DIR="${TTS_DIR}/voices"
TMP_DIR="$(mktemp -d)"
ARCH="$(uname -m)"

case "${ARCH}" in
  x86_64|amd64) PLATFORM="x86_64" ;;
  aarch64|arm64) PLATFORM="aarch64" ;;
  *)
    echo "Unsupported architecture: ${ARCH}" >&2
    exit 1
    ;;
esac

PIPER_BIN_URL="${PIPER_BIN_URL:-https://github.com/rhasspy/piper/releases/latest/download/piper_linux_${PLATFORM}.tar.gz}"
VOICE_NAME="${VOICE_NAME:-en_GB-northern_english_male-medium}"
VOICE_URL="${VOICE_URL:-https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_GB/northern_english_male/medium/${VOICE_NAME}.onnx?download=true}"
VOICE_CONFIG_URL="${VOICE_CONFIG_URL:-https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_GB/northern_english_male/medium/${VOICE_NAME}.onnx.json?download=true}"

mkdir -p "${PIPER_DIR}" "${VOICE_DIR}"

echo "Downloading Piper binary from:"
echo "  ${PIPER_BIN_URL}"
curl -L "${PIPER_BIN_URL}" -o "${TMP_DIR}/piper.tar.gz"
tar -xzf "${TMP_DIR}/piper.tar.gz" -C "${PIPER_DIR}" --strip-components=1
chmod +x "${PIPER_DIR}/piper" || true

echo "Downloading Piper voice:"
echo "  ${VOICE_URL}"
curl -L "${VOICE_URL}" -o "${VOICE_DIR}/${VOICE_NAME}.onnx"
curl -L "${VOICE_CONFIG_URL}" -o "${VOICE_DIR}/${VOICE_NAME}.onnx.json"

echo
echo "Piper installed."
echo "Binary: ${PIPER_DIR}/piper"
echo "Voice:  ${VOICE_DIR}/${VOICE_NAME}.onnx"
echo
echo "Next:"
echo "  source ~/llama-web/bin/activate"
echo "  cd \"${ROOT_DIR}\""
echo "  uvicorn backend.app:app --host 127.0.0.1 --port 8010"
