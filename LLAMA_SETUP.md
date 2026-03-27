# Llama Setup

This app uses the same local Ubuntu/WSL Python environment pattern as the existing chatbot in:

- `C:\Users\ro22332\OneDrive - University of Bristol\MscR\VS Code\GitHub\AlphaEarth-Biomass\ChatBot\Llama_3.1_8B`

The current backend is configured to load this Hugging Face model by default:

- `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4`

That means you do **not** need to manually place model files into this repo if you are happy to let Hugging Face download/cache them automatically on first run.

## What You Need

- Windows with WSL/Ubuntu
- NVIDIA drivers working with WSL
- internet access the first time the model is downloaded
- enough disk space for the model cache
- the `llama-web` Python environment

## 1. Create Or Reuse The Python Environment

If you already have the environment from your original chatbot, reuse it:

```bash
source ~/llama-web/bin/activate
```

If you need to create it from scratch in Ubuntu:

```bash
python3 -m venv ~/llama-web
source ~/llama-web/bin/activate
pip install --upgrade pip
```

## 2. Install The Packages

These are the core packages used by the current working setup:

```bash
pip install fastapi "uvicorn[standard]" python-multipart
pip install torch torchvision torchaudio
pip install transformers accelerate autoawq
pip install faster-whisper
```

If you want the same packages as the Ben app itself:

```bash
cd "/mnt/c/Users/ro22332/OneDrive - University of Bristol/MscR/VS Code/GitHub/Talking_Ben"
pip install -r requirements.txt
```

## 3. Verify CUDA In Ubuntu

Check that PyTorch can see the NVIDIA GPU:

```bash
python - <<'PY'
import torch
print("cuda_available:", torch.cuda.is_available())
print("device_count:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i))
PY
```

On this machine, WSL currently exposes the NVIDIA GPU as CUDA device `0`.

## 4. How The Model Is Downloaded

The app loads this model id by default:

```python
hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4
```

When you first run the server, `transformers` will download the model into your Hugging Face cache automatically.

If you want to use a different model or a local path, set:

```bash
export MODEL_SOURCE="your-model-id-or-local-path"
```

For example:

```bash
export MODEL_SOURCE="hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4"
```

## 5. Launch The Original Generic Llama Chat App

From Ubuntu:

```bash
source ~/llama-web/bin/activate
cd "/mnt/c/Users/ro22332/OneDrive - University of Bristol/MscR/VS Code/GitHub/AlphaEarth-Biomass/ChatBot/Llama_3.1_8B"
uvicorn server:app --host 127.0.0.1 --port 8000
```

Open:

- `http://127.0.0.1:8000`
- `http://127.0.0.1:8000/docs`

## 6. Launch The Talking Ben App

From Ubuntu:

```bash
source ~/llama-web/bin/activate
cd "/mnt/c/Users/ro22332/OneDrive - University of Bristol/MscR/VS Code/GitHub/Talking_Ben"
./run_talking_ben.sh
```

Open:

- `http://127.0.0.1:8010`

## 7. Optional Environment Variables

Useful runtime overrides:

```bash
export GPU_INDEX=0
export MODEL_SOURCE="hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4"
export MAX_NEW_TOKENS=220
```

Then start the app normally.

## 8. Notes

- The model loads lazily in the Ben app, so the GPU may show `0 MiB` until you send the first message.
- If the first request is slow, that is usually model download or model warmup.
- If you want speech, keep the Piper setup from the main repo README.
- If a port is already in use, stop the old process or change the port.
