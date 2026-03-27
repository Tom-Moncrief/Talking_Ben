# Talking Ben Local

Local parody Talking Ben-style app backed by a local Llama model, with browser UI, interaction hotspots, phone mode, microphone flow, and local speech backends.

For the underlying Llama environment, model download, and launch flow, see:

- [`LLAMA_SETUP.md`](/C:/Users/ro22332/OneDrive%20-%20University%20of%20Bristol/MscR/VS%20Code/GitHub/Talking_Ben/LLAMA_SETUP.md)

## Structure

- `backend/app.py`: FastAPI backend and model/speech routes
- `frontend/`: static UI
- `generated_audio/`: runtime-generated WAV files

## Run

This repo already has a Ubuntu/WSL environment for the chatbot. The easiest path is to reuse `llama-web`.

Activate it from Ubuntu:

```bash
source ~/llama-web/bin/activate
```

Install any missing dependencies inside that environment:

```bash
pip install -r requirements.txt
```

From the Ubuntu shell, change into the repo and start the app:

```bash
source ~/llama-web/bin/activate
cd "/mnt/c/Users/ro22332/OneDrive - University of Bristol/MscR/VS Code/GitHub/Talking_Ben"
./run_talking_ben.sh
uvicorn backend.app:app --host 127.0.0.1 --port 8010
```

Open in the browser on Windows:

```text
http://127.0.0.1:8010
```

## Piper Setup

To install a local Piper binary and a default deeper British male voice into this project:

```bash
cd "/mnt/c/Users/ro22332/OneDrive - University of Bristol/MscR/VS Code/GitHub/Talking_Ben"
chmod +x scripts/setup_piper.sh run_talking_ben.sh
./scripts/setup_piper.sh
```

Then run the app with the bundled Piper paths auto-wired:

```bash
source ~/llama-web/bin/activate
cd "/mnt/c/Users/ro22332/OneDrive - University of Bristol/MscR/VS Code/GitHub/Talking_Ben"
./run_talking_ben.sh
```

The setup script defaults to the official Piper Linux release and the official `en_GB-northern_english_male-medium` voice. You can override those with `PIPER_BIN_URL`, `VOICE_URL`, and `VOICE_CONFIG_URL` if you want a different voice.

## Optional Environment Variables

- `MODEL_SOURCE`: Hugging Face model id or local model path
- `GPU_INDEX`: CUDA device index
- `MAX_NEW_TOKENS`: default reply cap
- `WHISPER_MODEL`: faster-whisper model size, default `base`
- `STT_COMPUTE_TYPE`: faster-whisper compute type, default `int8`
- `PIPER_EXE`: path to `piper.exe`
- `PIPER_MODEL`: path to a Piper voice model file
- `PIPER_CONFIG`: optional Piper config path
- `PIPER_LENGTH_SCALE`: Piper speaking length scale, default `1.16`
- `PIPER_NOISE_SCALE`: Piper noise scale, default `0.55`
- `PIPER_NOISE_W`: Piper noise width, default `0.72`
- `PIPER_SENTENCE_SILENCE`: Piper sentence silence in seconds, default `0.32`
- `TTS_RATE`: speech rate tuning, default `-1`
- `TTS_PITCH`: lower values sound deeper with `espeak`, default `38`
- `TTS_SPEED`: speech speed for `espeak`, default `138`
- `TTS_GAP`: word gap for `espeak`, default `7`
- `TTS_VOLUME`: speech volume, default `145`
- `TTS_VOICE`: Linux `espeak` voice id, default `en+m3`

## Notes

- If `faster-whisper` is unavailable, the UI falls back to browser speech recognition when possible.
- On Linux/WSL, local TTS prefers the project-local Piper install in `tts/piper` and `tts/voices`, otherwise `espeak-ng` / `espeak` if installed. If neither is present, the browser speech engine is used as a last resort.
- On native Windows, the backend falls back to built-in Windows SAPI for local WAV generation.
- The TTS output is pre-processed to add slightly heavier pauses and a slower, lower comic delivery by default.
- The model is loaded lazily on first chat request so the UI can start even before the LLM is warm.
