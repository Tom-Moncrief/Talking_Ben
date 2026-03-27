from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

try:
    from mutagen import File as MutagenFile
except Exception:  # pragma: no cover
    MutagenFile = None


REPO_ROOT = Path(__file__).resolve().parents[2]
PIPELINE_ROOT = Path(__file__).resolve().parents[1]
SOURCE_AUDIO_DIR = REPO_ROOT / "generated_audio" / "Predone sounds"
WORKSPACE_DIR = PIPELINE_ROOT / "workspace"
MANIFEST_DIR = WORKSPACE_DIR / "manifests"
PREPARED_DIR = WORKSPACE_DIR / "prepared_dataset"
AUGMENTED_DIR = WORKSPACE_DIR / "augmented_dataset"
TRAINING_DIR = WORKSPACE_DIR / "training"
EXPORTS_DIR = WORKSPACE_DIR / "exports"


TRANSCRIPT_MAP = {
    "yes": "Yes.",
    "no": "No.",
    "hmm": "Hmm.",
    "hmhmhm": "Hm hm hm.",
    "hoho": "Ho ho.",
    "hohoho": "Ho ho ho!",
    "ahaaha": "Ahahaha.",
    "hehehe": "Hehehe.",
    "uhh": "Uhh.",
    "shhhhh": "Shhhhh.",
    "ben": "Ben.",
    "nananana": "Na na na na.",
}

SPEECH_CANDIDATES = {
    "yes",
    "no",
    "hmm",
    "hmhmhm",
    "hoho",
    "hohoho",
    "ahaaha",
    "hehehe",
    "uhh",
    "shhhhh",
    "ben",
    "nananana",
}

VOCAL_NOISE_PREFIXES = {"grr", "snoring", "burp"}
FOLEY_PREFIXES = {"lab", "phone", "newspaper", "bottle", "picture", "swipe", "poke", "petting", "whistle"}


def ensure_workspace() -> None:
    for path in [WORKSPACE_DIR, MANIFEST_DIR, PREPARED_DIR, AUGMENTED_DIR, TRAINING_DIR, EXPORTS_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def list_audio_files(folder: Path | None = None) -> list[Path]:
    folder = folder or SOURCE_AUDIO_DIR
    if not folder.exists():
        return []
    return sorted([p for p in folder.iterdir() if p.is_file()])


def stem_key(name: str) -> str:
    stem = Path(name).stem.lower()
    stem = stem.replace(" (1)", "")
    return re.sub(r"[^a-z]+", "", stem)


def prefix_key(name: str) -> str:
    stem = Path(name).stem.lower().replace(" (1)", "")
    match = re.match(r"([a-z]+)", stem)
    return match.group(1) if match else stem


def classify_file(path: Path) -> str:
    key = stem_key(path.name)
    prefix = prefix_key(path.name)
    if key in SPEECH_CANDIDATES:
        return "speech_candidate"
    if prefix in VOCAL_NOISE_PREFIXES:
        return "vocal_noise"
    if prefix in FOLEY_PREFIXES:
        return "foley"
    return "unclear"


def transcript_guess(path: Path) -> str:
    return TRANSCRIPT_MAP.get(stem_key(path.name), "")


def duration_seconds(path: Path) -> float | None:
    if MutagenFile is None:
        return None
    try:
        audio = MutagenFile(path)
        if audio and getattr(audio, "info", None) and hasattr(audio.info, "length"):
            return float(audio.info.length)
    except Exception:
        return None
    return None


def summarize_dataset(files: list[Path]) -> dict[str, Any]:
    ext_counts = Counter(path.suffix.lower() for path in files)
    prefix_counts = Counter(prefix_key(path.name) for path in files)
    category_counts = Counter(classify_file(path) for path in files)
    total_bytes = sum(path.stat().st_size for path in files)
    durations = [d for d in (duration_seconds(path) for path in files) if d is not None]
    return {
        "file_count": len(files),
        "extensions": dict(ext_counts),
        "prefix_counts": dict(prefix_counts),
        "category_counts": dict(category_counts),
        "total_bytes": total_bytes,
        "total_megabytes": round(total_bytes / (1024 * 1024), 3),
        "total_seconds": round(sum(durations), 2) if durations else None,
        "average_seconds": round(sum(durations) / len(durations), 2) if durations else None,
    }


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def boolish(value: str | bool | int | None) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value != 0
    if value is None:
        return False
    return value.strip().lower() in {"1", "true", "yes", "y"}


def choose_reference_rows(rows: list[dict[str, str]], limit: int = 8) -> list[dict[str, str]]:
    eligible = [row for row in rows if boolish(row.get("use_for_training"))]
    random.Random(17).shuffle(eligible)
    return eligible[:limit]
