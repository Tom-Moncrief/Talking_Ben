#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE_NAME="${IMAGE_NAME:-talking-ben-piper-train}"

docker build -f "$ROOT_DIR/docker/Dockerfile.piper-train" -t "$IMAGE_NAME" "$ROOT_DIR"

docker run --rm -it \
  --gpus all \
  -v "$ROOT_DIR:/workspace" \
  -w /workspace \
  "$IMAGE_NAME" \
  /bin/bash
