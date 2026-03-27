#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export PIPER_EXE="${PIPER_EXE:-${ROOT_DIR}/tts/piper/piper}"
if [[ -z "${PIPER_MODEL:-}" ]]; then
  FIRST_MODEL="$(find "${ROOT_DIR}/tts/voices" -maxdepth 1 -name '*.onnx' | sort | head -n 1 || true)"
  if [[ -n "${FIRST_MODEL}" ]]; then
    export PIPER_MODEL="${FIRST_MODEL}"
  fi
fi

if [[ -z "${FINETUNED_PIPER_MODEL:-}" ]]; then
  FINETUNED_MODEL="${ROOT_DIR}/voice_finetune/workspace/exports/ben_character.onnx"
  if [[ -f "${FINETUNED_MODEL}" ]]; then
    export FINETUNED_PIPER_MODEL="${FINETUNED_MODEL}"
  fi
fi

if [[ -z "${FINETUNED_PIPER_CONFIG:-}" ]]; then
  FINETUNED_CONFIG="${ROOT_DIR}/voice_finetune/workspace/exports/ben_character.onnx.json"
  if [[ -f "${FINETUNED_CONFIG}" ]]; then
    export FINETUNED_PIPER_CONFIG="${FINETUNED_CONFIG}"
  fi
fi

exec uvicorn backend.app:app --host 127.0.0.1 --port 8010
