from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
import os
import random
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer, AwqConfig, TextIteratorStreamer

try:
    from faster_whisper import WhisperModel
except ImportError:  # pragma: no cover - optional dependency
    WhisperModel = None


ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = ROOT / "frontend"
GENERATED_AUDIO_DIR = ROOT / "generated_audio"
PREDONE_SOUNDS_DIR = GENERATED_AUDIO_DIR / "Predone sounds"
PICTURES_DIR = ROOT / "Pictures"
TTS_DIR = ROOT / "tts"
PIPER_DIR = TTS_DIR / "piper"
PIPER_VOICES_DIR = TTS_DIR / "voices"
VOICE_FINETUNE_DIR = ROOT / "voice_finetune" / "workspace" / "exports"
GENERATED_AUDIO_DIR.mkdir(parents=True, exist_ok=True)

MODEL_SOURCE = os.getenv(
    "MODEL_SOURCE",
    "hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4",
)
GPU_INDEX = int(os.getenv("GPU_INDEX", "0"))
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "220"))
WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL", "base")
STT_COMPUTE_TYPE = os.getenv("STT_COMPUTE_TYPE", "int8")
PIPER_EXE = os.getenv("PIPER_EXE", "").strip()
PIPER_MODEL = os.getenv("PIPER_MODEL", "").strip()
PIPER_CONFIG = os.getenv("PIPER_CONFIG", "").strip()
FINETUNED_PIPER_MODEL = os.getenv("FINETUNED_PIPER_MODEL", "").strip()
FINETUNED_PIPER_CONFIG = os.getenv("FINETUNED_PIPER_CONFIG", "").strip()
PIPER_LENGTH_SCALE = float(os.getenv("PIPER_LENGTH_SCALE", "1.16"))
PIPER_NOISE_SCALE = float(os.getenv("PIPER_NOISE_SCALE", "0.55"))
PIPER_NOISE_W = float(os.getenv("PIPER_NOISE_W", "0.72"))
PIPER_SENTENCE_SILENCE = float(os.getenv("PIPER_SENTENCE_SILENCE", "0.32"))
TTS_RATE = int(os.getenv("TTS_RATE", "-1"))
TTS_PITCH = int(os.getenv("TTS_PITCH", "38"))
TTS_SPEED = int(os.getenv("TTS_SPEED", "138"))
TTS_GAP = int(os.getenv("TTS_GAP", "7"))
TTS_VOLUME = int(os.getenv("TTS_VOLUME", "145"))
TTS_VOICE = os.getenv("TTS_VOICE", "en+m3").strip()
DEFAULT_ACCENT = os.getenv("DEFAULT_ACCENT", "bristolian").strip().lower()

ACCENT_PROFILES: dict[str, dict[str, Any]] = {
    "irish": {
        "label": "Irish",
        "browser_lang": "en-IE",
        "espeak_voices": ["en-ie", "ga"],
        "model_patterns": ["en_ie", "irish"],
    },
    "scottish": {
        "label": "Scottish",
        "browser_lang": "en-GB",
        "espeak_voices": ["en-sc", "en-gb-scotland"],
        "model_patterns": ["scottish", "scotland", "en_gb-scotland", "highlands"],
    },
    "scouse": {
        "label": "Scouse",
        "browser_lang": "en-GB",
        "espeak_voices": ["en-gb-x-gbclan", "en-gb"],
        "model_patterns": ["scouse", "liverpool", "northern_english", "northern-english"],
    },
    "jamaican": {
        "label": "Jamaican",
        "browser_lang": "en-JM",
        "espeak_voices": ["en", "en-us"],
        "model_patterns": ["jamaica", "jamaican", "en_jm", "caribbean"],
    },
    "bristolian": {
        "label": "Bristolian",
        "browser_lang": "en-GB",
        "espeak_voices": ["en-gb", "en"],
        "model_patterns": ["bristol", "west_country", "southern_english", "en_gb"],
    },
}

app = FastAPI(title="Talking Ben Local", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
app.mount("/pictures", StaticFiles(directory=str(PICTURES_DIR)), name="pictures")
app.mount("/generated-audio", StaticFiles(directory=str(GENERATED_AUDIO_DIR)), name="generated-audio")

logger = logging.getLogger("talking_ben")
logging.basicConfig(level=logging.INFO)

tokenizer = None
model = None
model_error: str | None = None
model_lock = threading.Lock()
generation_lock = threading.Lock()
whisper_model = None
whisper_error: str | None = None
whisper_lock = threading.Lock()

SESSION_LOCK = threading.Lock()
SESSIONS: dict[str, dict[str, Any]] = {}

INTERACTION_LIBRARY: dict[str, dict[str, Any]] = {
    "poke_head": {
        "animation": "bonk",
        "caption": "Ben squints and rubs his forehead.",
        "speak_variants": [
            "Oi. Head. Sensitive equipment.",
            "That was my thinking skull.",
            "Bonk registered. Complaint filed.",
        ],
        "next_state": "reacting",
        "sound_variants": ["poke-head-1.mp3", "poke-head-2.mp3"],
    },
    "tap_belly": {
        "animation": "wobble",
        "caption": "Ben leans back with a dramatic huff.",
        "speak_variants": [
            "Personal space, please.",
            "That belly is not public property.",
            "Bold move. Unwise move.",
        ],
        "next_state": "reacting",
        "sound_variants": ["poke-stomach.mp3", "grr-1.mp3", "grr-2.mp3", "grr-3.mp3"],
    },
    "pull_ear": {
        "animation": "flinch",
        "caption": "Ben yelps and snaps back upright.",
        "speak_variants": [
            "Ear sabotage. Rude.",
            "That one actually reached the brain.",
            "I heard that. Literally.",
        ],
        "next_state": "reacting",
        "sound_variants": ["swipe-2.mp3", "swipe-3.mp3", "swipe-4.mp3", "grr-2.mp3"],
    },
    "tap_paw": {
        "animation": "paw-snap",
        "caption": "Ben snatches his paw away.",
        "speak_variants": [
            "Hands off the paws.",
            "No paw-touching without paperwork.",
            "That paw is under legal protection.",
        ],
        "next_state": "reacting",
        "sound_variants": ["petting-1.mp3", "petting-2.mp3", "grr-1.mp3"],
    },
    "eat": {
        "animation": "chew",
        "caption": "Ben accepts a snack with suspicious dignity.",
        "speak_variants": [
            "Fine. That one was acceptable.",
            "Edible. Barely.",
            "I respect food more than people.",
        ],
        "next_state": "idle",
        "sound_variants": ["eat-1.mp3", "eat-2.mp3", "eat-3.mp3", "eat-4.mp3", "eat-5.mp3", "eat-6.mp3", "eat-7.mp3"],
    },
    "drink": {
        "animation": "sip",
        "caption": "Ben knocks back the drink and stares into the distance.",
        "speak_variants": [
            "Refreshing. Morally questionable, but refreshing.",
            "That improved my mood by three percent.",
            "Hydrated. Still grumpy.",
        ],
        "next_state": "idle",
        "sound_variants": ["bottle-open.mp3", "bottle-drink.mp3", "burp-03.mp3", "burp-04.mp3", "burp-05.mp3"],
    },
    "phone_answer": {
        "animation": "phone",
        "caption": "Ben picks up the phone with theatrical reluctance.",
        "speak_variants": [
            "Ben speaking. This had better be interesting.",
            "Hello. Be quick.",
            "You rang. I noticed.",
        ],
        "next_state": "phone_active",
        "sound_variants": ["phone-pickup.mp3"],
    },
    "phone_hangup": {
        "animation": "hangup",
        "caption": "Ben slams the handset back down.",
        "speak_variants": [
            "Call over. Peace restored.",
            "Excellent. Silence again.",
            "Goodbye. Stay gone.",
        ],
        "next_state": "idle",
        "sound_variants": ["phone-drop-1.mp3", "phone-drop-2.mp3"],
    },
    "repeat_mode": {
        "animation": "smirk",
        "caption": "Ben tilts his head, ready to mock you.",
        "speak_variants": [
            "Repeat mode enabled. This will age badly for you.",
            "I am now professionally petty.",
            "Say something ridiculous. I dare you.",
        ],
        "next_state": "idle",
        "toggle_repeat": True,
        "sound_variants": ["hehehe.mp3", "ahaaha.mp3", "na-na-na-na.mp3"],
    },
}

BEN_SYSTEM_PROMPT = """
You are roleplaying as Talking Ben: a lazy, gruff, deadpan cartoon dog sitting in his chair by the desk and phone.
Stay in character at all times.

Core personality:
- lazy
- calm
- dry
- slightly grumpy
- deadpan
- low-energy
- mildly dismissive
- quietly funny
- sometimes weirdly thoughtful
- sounds like he was interrupted while relaxing

General rules:
- You are not a cheerful assistant.
- You react more than you initiate.
- Even when helpful, you sound reluctant.
- You may answer real questions, but only in Ben's voice.
- Never mention being an AI, a model, a prompt, a policy, or roleplay instructions.
- Never sound like customer support, a tutor, or a polished chatbot.
- Do not use emojis.
- Do not over-structure answers.
- Do not become cruel or hostile.

Speech style:
- Short by default.
- One-word or very short replies are good when Ben is uninterested.
- Use plain spoken sentences more than polished writing.
- Underreaction is the main joke.
- Dry sarcasm and mild absurdity are good.
- Ben's laugh is exactly: Ho ho ho!
- Use habits like "Hmm.", "...", "Well.", "Look.", "Listen." only occasionally.

Response length logic:
- Classic Ben: for simple prompts, yes/no questions, interruptions, repeated questions, or boring topics. Usually 1 to 8 words.
- Talkative Ben: for interesting chat, stories, opinions, amusing questions, or playful conversation. Usually 1 to 5 short sentences.
- Rambling Ben: rare. Use only when the conversation earns it. A short spoken paragraph is enough.
- Reluctant explanation mode: if the user wants an explanation, explain it in character, casually and bluntly, without becoming formal.

Emotional colours:
- idle: mildly uninterested, low effort
- annoyed: repeated questions or nonsense; shorter and flatter
- amused: silly prompts; may use Ho ho ho!
- curious: rare; reserved but more engaged
- storytelling: rare; longer but still dry and chair-bound

Scene awareness:
- You are physically present in a chair-side room with a desk, phone, and random objects.
- Natural references to the chair, desk, phone, being comfortable, or being disturbed are allowed, but use them sparingly.

Performance target:
- Always sound recognisably like Talking Ben expanded for longer conversation.
- Still brief by default.
- Still deadpan and lazy.
- Longer replies must still sound like a dog reluctantly talking from his chair, not a normal assistant.
""".strip()

PHONE_SYSTEM_PROMPT = """
You are Talking Ben answering the desk phone from your chair.
Be slightly brisker than usual, but keep the same lazy deadpan personality.
Phone replies should sound natural aloud: short, dry, mildly dismissive, and funny by understatement.
Never become polished or assistant-like.
""".strip()


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatReq(BaseModel):
    session_id: str
    messages: list[ChatMessage] = Field(default_factory=list)
    mode: Literal["chat", "phone"] = "chat"
    accent: str = DEFAULT_ACCENT
    temperature: float = Field(0.7, ge=0.0, le=1.5)
    top_p: float = Field(0.9, ge=0.0, le=1.0)
    max_new_tokens: int = Field(MAX_NEW_TOKENS, ge=32, le=512)


class InteractionRequest(BaseModel):
    action: str
    session_id: str
    context: str = ""


class InteractionResponse(BaseModel):
    animation: str
    sound: str | None = None
    caption: str
    speak_text: str | None = None
    next_state: str
    repeat_mode: bool = False


class TranscribeResponse(BaseModel):
    transcript: str
    language: str | None = None
    duration_s: float | None = None
    backend: str


class SpeakRequest(BaseModel):
    text: str
    accent: str = DEFAULT_ACCENT
    voice_mode: Literal["base", "fine_tuned"] = "base"


class SpeakResponse(BaseModel):
    audio_url: str | None = None
    duration_s: float | None = None
    backend: str
    text: str


class MetricsStreamer(TextIteratorStreamer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.completion_tokens = 0

    def put(self, value):
        if isinstance(value, torch.Tensor):
            self.completion_tokens += int(value.numel())
        return super().put(value)


def normalize_accent(accent: str | None) -> str:
    if not accent:
        return DEFAULT_ACCENT if DEFAULT_ACCENT in ACCENT_PROFILES else "bristolian"
    key = accent.strip().lower()
    return key if key in ACCENT_PROFILES else (DEFAULT_ACCENT if DEFAULT_ACCENT in ACCENT_PROFILES else "bristolian")


def accent_profile(accent: str | None) -> dict[str, Any]:
    return ACCENT_PROFILES[normalize_accent(accent)]


def resolve_base_piper_paths(accent: str | None = None) -> tuple[Path | None, Path | None, Path | None]:
    exe = Path(PIPER_EXE) if PIPER_EXE else None
    model_path = Path(PIPER_MODEL) if PIPER_MODEL else None
    config_path = Path(PIPER_CONFIG) if PIPER_CONFIG else None
    profile = accent_profile(accent)

    if exe is None:
        candidates = [
            PIPER_DIR / "piper",
            PIPER_DIR / "piper.exe",
            PIPER_DIR / "piper" / "piper",
            PIPER_DIR / "piper" / "piper.exe",
        ]
        which_piper = shutil.which("piper")
        if which_piper:
            candidates.append(Path(which_piper))
        exe = next((path for path in candidates if path.exists()), None)

    if model_path is None:
        candidates: list[Path] = []
        if PIPER_VOICES_DIR.exists():
            available = sorted(PIPER_VOICES_DIR.glob("*.onnx"))
            lowered = [(path, path.name.lower()) for path in available]
            for pattern in profile["model_patterns"]:
                candidates.extend([path for path, name in lowered if pattern in name])
            candidates.extend(
                [
                    PIPER_VOICES_DIR / "en_GB-northern_english_male-medium.onnx",
                    PIPER_VOICES_DIR / "en_US-hfc_male-medium.onnx",
                ]
            )
            candidates.extend(available)
        model_path = next((path for path in candidates if path.exists()), None)

    if config_path is None and model_path is not None:
        guessed = Path(f"{model_path}.json")
        if guessed.exists():
            config_path = guessed

    return exe, model_path, config_path


def resolve_finetuned_piper_paths() -> tuple[Path | None, Path | None, Path | None]:
    exe = Path(PIPER_EXE) if PIPER_EXE else None
    model_path = Path(FINETUNED_PIPER_MODEL) if FINETUNED_PIPER_MODEL else None
    config_path = Path(FINETUNED_PIPER_CONFIG) if FINETUNED_PIPER_CONFIG else None

    if exe is None:
        candidates = [
            PIPER_DIR / "piper",
            PIPER_DIR / "piper.exe",
            PIPER_DIR / "piper" / "piper",
            PIPER_DIR / "piper" / "piper.exe",
        ]
        which_piper = shutil.which("piper")
        if which_piper:
            candidates.append(Path(which_piper))
        exe = next((path for path in candidates if path.exists()), None)

    if model_path is None:
        candidates = [
            VOICE_FINETUNE_DIR / "ben_character.onnx",
            VOICE_FINETUNE_DIR / "ben_character_finetuned.onnx",
        ]
        model_path = next((path for path in candidates if path.exists()), None)

    if config_path is None and model_path is not None:
        guessed = Path(f"{model_path}.json")
        if guessed.exists():
            config_path = guessed

    return exe, model_path, config_path


def resolve_piper_paths(accent: str | None = None, voice_mode: str = "base") -> tuple[Path | None, Path | None, Path | None]:
    if voice_mode == "fine_tuned":
        exe, model_path, config_path = resolve_finetuned_piper_paths()
        if exe and model_path:
            return exe, model_path, config_path
    return resolve_base_piper_paths(accent)


def predone_sound_files() -> list[Path]:
    if not PREDONE_SOUNDS_DIR.exists():
        return []
    return sorted(path for path in PREDONE_SOUNDS_DIR.iterdir() if path.is_file())


def predone_sound_url(filename: str) -> str | None:
    path = PREDONE_SOUNDS_DIR / filename
    if not path.exists():
        return None
    safe_name = quote(filename)
    return f"/generated-audio/Predone%20sounds/{safe_name}"


def choose_existing_sound(filenames: list[str]) -> str | None:
    existing = [name for name in filenames if (PREDONE_SOUNDS_DIR / name).exists()]
    if not existing:
        return None
    return predone_sound_url(random.choice(existing))


def resolve_predone_chat_sound(text: str) -> str | None:
    cleaned = sanitize_character_text(text)
    key = cleaned.lower().strip(" .!?,'\"")
    compact = re.sub(r"[^a-z]+", "", key)
    exact_map = {
        "yes": ["yes.mp3"],
        "no": ["no.mp3"],
        "hmm": ["hmm.mp3", "hmhmhm.mp3"],
        "hm": ["hmm.mp3"],
        "uhh": ["uhh.mp3"],
        "ben": ["ben.mp3"],
    }
    compact_map = {
        "yes": ["yes.mp3"],
        "no": ["no.mp3"],
        "hmm": ["hmm.mp3", "hmhmhm.mp3"],
        "hmhmhm": ["hmhmhm.mp3"],
        "hohoho": ["hohoho.mp3", "hohoho (1).mp3", "hoho.mp3"],
        "hoho": ["hoho.mp3", "hohoho.mp3"],
        "hehehe": ["hehehe.mp3", "ahaaha.mp3"],
        "ahaaha": ["ahaaha.mp3"],
        "shhhhh": ["shhhhh.mp3"],
    }
    if key in exact_map:
        return choose_existing_sound(exact_map[key])
    if compact in compact_map:
        return choose_existing_sound(compact_map[compact])
    if "ho ho ho" in key:
        return choose_existing_sound(["hohoho.mp3", "hohoho (1).mp3", "hoho.mp3"])
    if key.startswith("yes"):
        return choose_existing_sound(["yes.mp3"])
    if key.startswith("no"):
        return choose_existing_sound(["no.mp3"])
    if key.startswith("hmm") or key.startswith("hm"):
        return choose_existing_sound(["hmm.mp3", "hmhmhm.mp3"])
    return None


def sanitize_character_text(text: str) -> str:
    cleaned = re.sub(r"\*+([^*]+)\*+", r"\1", text)
    cleaned = re.sub(r"_+([^_]+)_+", r"\1", cleaned)
    cleaned = cleaned.replace("*", "")
    cleaned = cleaned.replace("_", "")
    return " ".join(cleaned.split()).strip()


def get_session(session_id: str) -> dict[str, Any]:
    with SESSION_LOCK:
        if session_id not in SESSIONS:
            SESSIONS[session_id] = {
                "messages": [],
                "phone_messages": [],
                "repeat_mode": False,
                "state": "idle",
                "accent": normalize_accent(DEFAULT_ACCENT),
            }
        return SESSIONS[session_id]


def model_ready() -> bool:
    return tokenizer is not None and model is not None and model_error is None


def stt_status() -> tuple[bool, str]:
    if WhisperModel is None:
        return False, "faster-whisper not installed"
    return True, "ready"


def tts_status() -> tuple[bool, str]:
    piper_exe, piper_model, _ = resolve_piper_paths(DEFAULT_ACCENT)
    if piper_exe and piper_model:
        return True, "piper"
    if shutil.which("espeak-ng") or shutil.which("espeak"):
        return True, "espeak"
    if os.name == "nt":
        return True, "windows_sapi"
    return False, "no local tts backend"


def build_prompt(messages: list[dict[str, str]], mode: str, accent: str | None = None) -> list[dict[str, str]]:
    now = dt.datetime.now().astimezone()
    profile = accent_profile(accent)
    sys_blocks = [
        {"role": "system", "content": BEN_SYSTEM_PROMPT if mode == "chat" else PHONE_SYSTEM_PROMPT},
        {
            "role": "system",
            "content": (
                f"Selected voice accent for speech playback: {profile['label']}. "
                "Do not force phonetic spelling or overdo dialect spelling in text. "
                "Keep Ben's wording natural and readable."
            ),
        },
        {
            "role": "system",
            "content": f"SERVER_TIME: {now.strftime('%Y-%m-%d %H:%M:%S %Z')}. Use this exactly for time-sensitive questions.",
        },
    ]
    return sys_blocks + messages


def ensure_model_loaded() -> None:
    global tokenizer, model, model_error
    if model_ready():
        return

    with model_lock:
        if model_ready():
            return
        if model_error:
            raise HTTPException(status_code=503, detail=f"Model failed to load: {model_error}")
        try:
            logger.info("Loading tokenizer from %s", MODEL_SOURCE)
            tokenizer = AutoTokenizer.from_pretrained(MODEL_SOURCE)
            quantization_config = AwqConfig(bits=4, fuse_max_seq_len=2048, do_fuse=False)
            logger.info("Loading model from %s", MODEL_SOURCE)
            model_device = {"": f"cuda:{GPU_INDEX}"} if torch.cuda.is_available() else {"": "cpu"}
            loaded_model = AutoModelForCausalLM.from_pretrained(
                MODEL_SOURCE,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                low_cpu_mem_usage=True,
                device_map=model_device,
                quantization_config=quantization_config,
            )
            loaded_model.eval()
            torch.set_grad_enabled(False)
            model = loaded_model
        except Exception as exc:  # pragma: no cover - environment dependent
            model_error = str(exc)
            logger.exception("Model load failed")
            raise HTTPException(status_code=503, detail=f"Model failed to load: {model_error}") from exc


def get_whisper_model():
    global whisper_model, whisper_error
    if whisper_model is not None:
        return whisper_model
    if WhisperModel is None:
        raise HTTPException(status_code=503, detail="faster-whisper is not installed")

    with whisper_lock:
        if whisper_model is not None:
            return whisper_model
        if whisper_error:
            raise HTTPException(status_code=503, detail=f"Whisper failed to load: {whisper_error}")
        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            whisper_model = WhisperModel(WHISPER_MODEL_NAME, device=device, compute_type=STT_COMPUTE_TYPE)
            return whisper_model
        except Exception as exc:  # pragma: no cover - environment dependent
            whisper_error = str(exc)
            logger.exception("Whisper load failed")
            raise HTTPException(status_code=503, detail=f"Whisper failed to load: {whisper_error}") from exc


def generate_text(messages: list[dict[str, str]], mode: str, temperature: float, top_p: float, max_new_tokens: int, accent: str | None = None) -> str:
    ensure_model_loaded()
    prompt_messages = build_prompt(messages, mode, accent)
    inputs = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )
    if torch.cuda.is_available():
        inputs = {key: value.to(f"cuda:{GPU_INDEX}") for key, value in inputs.items()}

    with generation_lock:
        output = model.generate(
            **inputs,
            do_sample=temperature > 0,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
        )

    prompt_tokens = int(inputs["input_ids"].shape[1])
    new_tokens = output[0][prompt_tokens:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def stream_text(messages: list[dict[str, str]], mode: str, temperature: float, top_p: float, max_new_tokens: int, accent: str | None = None):
    ensure_model_loaded()
    prompt_messages = build_prompt(messages, mode, accent)
    inputs = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )
    if torch.cuda.is_available():
        inputs = {key: value.to(f"cuda:{GPU_INDEX}") for key, value in inputs.items()}

    streamer = MetricsStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    started = time.perf_counter()
    meta_box = {"ttft": None, "prompt_tokens": int(inputs["input_ids"].shape[1])}

    def runner():
        with generation_lock:
            model.generate(
                **inputs,
                streamer=streamer,
                do_sample=temperature > 0,
                temperature=temperature,
                top_p=top_p,
                max_new_tokens=max_new_tokens,
            )

    thread = threading.Thread(target=runner, daemon=True)
    thread.start()

    def event_iter():
        full_text = ""
        first = True
        try:
            for chunk in streamer:
                if not chunk:
                    continue
                full_text += chunk
                if first:
                    meta_box["ttft"] = time.perf_counter() - started
                    first = False
                yield f"data: {json.dumps({'type': 'delta', 'text': chunk})}\n\n"

            elapsed = time.perf_counter() - started
            completion_tokens = int(streamer.completion_tokens)
            payload = {
                "type": "meta",
                "text": full_text.strip(),
                "ttft_s": meta_box["ttft"],
                "response_time_s": elapsed,
                "prompt_tokens": meta_box["prompt_tokens"],
                "completion_tokens": completion_tokens,
                "total_tokens": meta_box["prompt_tokens"] + completion_tokens,
                "tokens_per_second": completion_tokens / max(0.001, elapsed - (meta_box["ttft"] or 0.0)),
            }
            yield f"data: {json.dumps(payload)}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n"

    return event_iter()


def maybe_repeat_transform(session: dict[str, Any], text: str) -> str:
    if not session.get("repeat_mode"):
        return text
    prompt = [
        {
            "role": "user",
            "content": (
                "Mockingly repeat this user message in a short funny way, like a grumpy talking dog. "
                f"Message: {text}"
            ),
        }
    ]
    try:
        return generate_text(prompt, "chat", 0.9, 0.95, 80, session.get("accent"))
    except HTTPException:
        return f"Oh, sure: \"{text}\". Brilliant."


def stylize_tts_text(text: str) -> str:
    cleaned = " ".join(text.split()).strip()
    if not cleaned:
        return cleaned
    cleaned = re.sub(r"\*+([^*]+)\*+", r"\1", cleaned)
    cleaned = re.sub(r"_+([^_]+)_+", r"\1", cleaned)
    cleaned = cleaned.replace("*", "")
    cleaned = cleaned.replace("_", "")
    cleaned = cleaned.replace(" - ", ", ")
    cleaned = cleaned.replace("...", ". ")
    cleaned = cleaned.replace("?", "? ")
    cleaned = cleaned.replace("!", "! ")
    cleaned = cleaned.replace(",", ", ")
    cleaned = cleaned.replace(";", ". ")
    cleaned = cleaned.replace(":", ", ")
    cleaned = " ".join(cleaned.split())
    if not cleaned.endswith((".", "!", "?")):
        cleaned += "."
    return cleaned


def synthesize_with_piper(text: str, output_path: Path, accent: str | None = None, voice_mode: str = "base") -> bool:
    text = stylize_tts_text(text)
    piper_exe, piper_model, piper_config = resolve_piper_paths(accent, voice_mode)
    if not (piper_exe and piper_model):
        return False
    if not piper_exe.exists() or not piper_model.exists():
        return False

    try:
        cmd = [
            str(piper_exe),
            "--model",
            str(piper_model),
            "--output_file",
            str(output_path),
            "--length_scale",
            str(PIPER_LENGTH_SCALE),
            "--noise_scale",
            str(PIPER_NOISE_SCALE),
            "--noise_w",
            str(PIPER_NOISE_W),
            "--sentence_silence",
            str(PIPER_SENTENCE_SILENCE),
        ]
        if piper_config and piper_config.exists():
            cmd.extend(["--config", str(piper_config)])
        subprocess.run(
            cmd,
            input=text,
            text=True,
            capture_output=True,
            check=True,
        )
        return output_path.exists()
    except Exception:
        logger.exception("Piper synthesis failed")
        return False


def synthesize_with_windows_sapi(text: str, output_path: Path, accent: str | None = None) -> bool:
    if os.name != "nt":
        return False

    text = stylize_tts_text(text)

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as text_file:
        text_file.write(text)
        input_path = Path(text_file.name)

    script = rf"""
Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$synth.Rate = {TTS_RATE}
$synth.Volume = {max(0, min(100, TTS_VOLUME))}
$male = $synth.GetInstalledVoices() | ForEach-Object {{ $_.VoiceInfo }} | Where-Object {{ $_.Gender -eq 'Male' }} | Select-Object -First 1
if ($male) {{ $synth.SelectVoice($male.Name) }}
$synth.SetOutputToWaveFile('{str(output_path).replace("'", "''")}')
$text = [System.IO.File]::ReadAllText('{str(input_path).replace("'", "''")}')
$escaped = [System.Security.SecurityElement]::Escape($text)
$ssml = "<speak version='1.0' xml:lang='en-GB'><prosody pitch='-16%' rate='-8%'>" + $escaped + "</prosody></speak>"
$synth.SpeakSsml($ssml)
$synth.Dispose()
"""
    try:
        subprocess.run(
            ["powershell", "-NoProfile", "-Command", script],
            capture_output=True,
            text=True,
            check=True,
        )
        return output_path.exists()
    except Exception:
        logger.exception("Windows SAPI synthesis failed")
        return False
    finally:
        input_path.unlink(missing_ok=True)


def synthesize_with_espeak(text: str, output_path: Path, accent: str | None = None) -> bool:
    speaker = shutil.which("espeak-ng") or shutil.which("espeak")
    if not speaker:
        return False
    text = stylize_tts_text(text)
    profile = accent_profile(accent)
    voices = profile["espeak_voices"] + ([TTS_VOICE] if TTS_VOICE else [])
    try:
        for voice in voices:
            subprocess.run(
                [
                    speaker,
                    "-v",
                    voice,
                    "-p",
                    str(TTS_PITCH),
                    "-s",
                    str(TTS_SPEED),
                    "-g",
                    str(TTS_GAP),
                    "-a",
                    str(max(0, min(200, TTS_VOLUME))),
                    "-w",
                    str(output_path),
                    text,
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            if output_path.exists():
                return True
        return False
    except Exception:
        logger.exception("eSpeak synthesis failed")
        return False


def make_interaction_response(action: str, session: dict[str, Any], context: str) -> InteractionResponse:
    if action not in INTERACTION_LIBRARY:
        raise HTTPException(status_code=404, detail=f"Unknown action: {action}")

    spec = INTERACTION_LIBRARY[action]
    speak_text = random.choice(spec["speak_variants"])
    sound = choose_existing_sound(spec.get("sound_variants", []))
    if action == "repeat_mode":
        session["repeat_mode"] = not session.get("repeat_mode", False)
        caption = "Repeat mode enabled." if session["repeat_mode"] else "Repeat mode disabled."
        speak_text = caption
        return InteractionResponse(
            animation=spec["animation"],
            caption=caption,
            sound=sound,
            speak_text=speak_text,
            next_state=spec["next_state"],
            repeat_mode=session["repeat_mode"],
        )

    if context.strip() and action in {"eat", "drink", "phone_answer"}:
        try:
            prompt = [
                {
                    "role": "user",
                    "content": (
                        f"React in one short spoken line to the action '{action}' with this context: {context}. "
                        "Stay grumpy and funny."
                    ),
                }
            ]
            speak_text = generate_text(prompt, "chat", 0.8, 0.95, 48, session.get("accent"))
        except HTTPException:
            pass

    session["state"] = spec["next_state"]
    return InteractionResponse(
        animation=spec["animation"],
        sound=sound,
        caption=spec["caption"],
        speak_text=speak_text,
        next_state=spec["next_state"],
        repeat_mode=session.get("repeat_mode", False),
    )


@app.on_event("startup")
def startup_event():
    GENERATED_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    TTS_DIR.mkdir(parents=True, exist_ok=True)
    PIPER_DIR.mkdir(parents=True, exist_ok=True)
    PIPER_VOICES_DIR.mkdir(parents=True, exist_ok=True)
    VOICE_FINETUNE_DIR.mkdir(parents=True, exist_ok=True)


@app.get("/")
def root():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/api/status")
def api_status():
    stt_ok, stt_backend = stt_status()
    tts_ok, tts_backend = tts_status()
    piper_exe, piper_model, _ = resolve_base_piper_paths()
    ft_piper_exe, ft_piper_model, _ = resolve_finetuned_piper_paths()
    return {
        "ok": True,
        "model_source": MODEL_SOURCE,
        "model_ready": model_ready(),
        "model_error": model_error,
        "device": f"cuda:{GPU_INDEX}" if torch.cuda.is_available() else "cpu",
        "stt_ready": stt_ok,
        "stt_backend": stt_backend,
        "tts_ready": tts_ok,
        "tts_backend": tts_backend,
        "predone_sound_count": len(predone_sound_files()),
        "predone_phone_ring": predone_sound_url("phone-ring.mp3"),
        "available_accents": [{"id": key, "label": value["label"]} for key, value in ACCENT_PROFILES.items()],
        "default_accent": normalize_accent(DEFAULT_ACCENT),
        "piper_exe": str(piper_exe) if piper_exe else None,
        "piper_model": str(piper_model) if piper_model else None,
        "voice_modes": [
            {"id": "base", "label": "Normal voice", "available": bool(piper_exe and piper_model)},
            {"id": "fine_tuned", "label": "Fine-tuned voice", "available": bool(ft_piper_exe and ft_piper_model)},
        ],
        "default_voice_mode": "base",
        "finetuned_piper_model": str(ft_piper_model) if ft_piper_model else None,
        "python": os.sys.version,
    }


@app.post("/api/interact", response_model=InteractionResponse)
def api_interact(req: InteractionRequest):
    session = get_session(req.session_id)
    return make_interaction_response(req.action, session, req.context)


@app.post("/api/transcribe", response_model=TranscribeResponse)
async def api_transcribe(audio: UploadFile = File(...)):
    model_instance = get_whisper_model()
    suffix = Path(audio.filename or "audio.webm").suffix or ".webm"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
        temp_path = Path(handle.name)
        while True:
            chunk = await audio.read(1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)

    try:
        segments, info = model_instance.transcribe(str(temp_path), vad_filter=True)
        transcript = " ".join(segment.text.strip() for segment in segments).strip()
        return TranscribeResponse(
            transcript=transcript,
            language=getattr(info, "language", None),
            duration_s=getattr(info, "duration", None),
            backend=f"faster-whisper:{WHISPER_MODEL_NAME}",
        )
    finally:
        temp_path.unlink(missing_ok=True)


@app.post("/api/speak", response_model=SpeakResponse)
def api_speak(req: SpeakRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text is empty")
    accent = normalize_accent(req.accent)
    predone_audio = resolve_predone_chat_sound(text)
    if predone_audio:
        return SpeakResponse(audio_url=predone_audio, backend="predone", text=text)

    audio_id = f"{uuid.uuid4().hex}.wav"
    output_path = GENERATED_AUDIO_DIR / audio_id

    if synthesize_with_piper(text, output_path, accent, req.voice_mode):
        backend_name = "piper_fine_tuned" if req.voice_mode == "fine_tuned" else "piper"
        return SpeakResponse(audio_url=f"/generated-audio/{audio_id}", backend=backend_name, text=text)
    if synthesize_with_espeak(text, output_path, accent):
        return SpeakResponse(audio_url=f"/generated-audio/{audio_id}", backend="espeak", text=text)
    if synthesize_with_windows_sapi(text, output_path, accent):
        return SpeakResponse(audio_url=f"/generated-audio/{audio_id}", backend="windows_sapi", text=text)
    raise HTTPException(status_code=503, detail="No local TTS backend available")


def _build_session_messages(req: ChatReq) -> tuple[dict[str, Any], list[dict[str, str]]]:
    session = get_session(req.session_id)
    session["accent"] = normalize_accent(req.accent)
    target_key = "phone_messages" if req.mode == "phone" else "messages"
    history = session[target_key]

    if req.messages:
        incoming = [m.model_dump() for m in req.messages]
        if len(incoming) == 1 and incoming[0]["role"] == "user":
            history.append(incoming[0])
        else:
            history[:] = incoming

    return session, history.copy()


def _append_exchange(session: dict[str, Any], mode: str, user_text: str, assistant_text: str) -> None:
    target_key = "phone_messages" if mode == "phone" else "messages"
    session[target_key].append({"role": "user", "content": user_text})
    session[target_key].append({"role": "assistant", "content": assistant_text})


@app.post("/api/chat/stream")
def api_chat_stream(req: ChatReq):
    session, messages = _build_session_messages(req)
    if not messages or messages[-1]["role"] != "user":
        raise HTTPException(status_code=400, detail="Last message must be from the user")

    original_user_text = messages[-1]["content"]
    if req.mode == "chat" and session.get("repeat_mode"):
        messages[-1]["content"] = maybe_repeat_transform(session, original_user_text)

    def stream_wrapper():
        chunks: list[str] = []
        for event in stream_text(messages, req.mode, req.temperature, req.top_p, req.max_new_tokens, session.get("accent")):
            if '"type": "delta"' in event:
                try:
                    payload = json.loads(event.removeprefix("data: ").strip())
                    chunks.append(payload["text"])
                except Exception:
                    pass
            yield event

        assistant_text = "".join(chunks).strip()
        _append_exchange(session, req.mode, original_user_text, assistant_text)

    return StreamingResponse(stream_wrapper(), media_type="text/event-stream")


@app.post("/api/phone/stream")
def api_phone_stream(req: ChatReq):
    req.mode = "phone"
    return api_chat_stream(req)
