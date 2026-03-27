from __future__ import annotations

import argparse
import math
import wave
from pathlib import Path

import numpy as np

from common import AUGMENTED_DIR, PREPARED_DIR, ensure_workspace, write_json


AUGMENTATION_PRESETS = {
    "light": [
        {"name": "gain_up_slow", "gain_db": 1.5, "speed": 0.97, "pitch_semitones": 0.0, "pre_silence_ms": 15, "post_silence_ms": 40},
        {"name": "gain_down_fast", "gain_db": -1.2, "speed": 1.03, "pitch_semitones": 0.0, "pre_silence_ms": 5, "post_silence_ms": 30},
        {"name": "pitch_down", "gain_db": 0.0, "speed": 1.0, "pitch_semitones": -0.35, "pre_silence_ms": 10, "post_silence_ms": 25},
    ],
    "medium": [
        {"name": "gain_up_slow", "gain_db": 1.5, "speed": 0.97, "pitch_semitones": 0.0, "pre_silence_ms": 15, "post_silence_ms": 40},
        {"name": "gain_down_fast", "gain_db": -1.2, "speed": 1.03, "pitch_semitones": 0.0, "pre_silence_ms": 5, "post_silence_ms": 30},
        {"name": "pitch_down", "gain_db": 0.0, "speed": 1.0, "pitch_semitones": -0.35, "pre_silence_ms": 10, "post_silence_ms": 25},
        {"name": "pitch_up", "gain_db": 0.0, "speed": 1.0, "pitch_semitones": 0.35, "pre_silence_ms": 8, "post_silence_ms": 20},
        {"name": "slow_dark", "gain_db": -0.5, "speed": 0.95, "pitch_semitones": -0.2, "pre_silence_ms": 20, "post_silence_ms": 45},
    ],
}


def read_wav_pcm16(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        sample_width = handle.getsampwidth()
        sample_rate = handle.getframerate()
        frames = handle.readframes(handle.getnframes())
    if sample_width != 2:
        raise ValueError(f"Expected 16-bit PCM WAV: {path}")
    samples = np.frombuffer(frames, dtype="<i2")
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1).astype(np.int16)
    return samples.astype(np.int16, copy=False), sample_rate


def write_wav_pcm16(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(samples.astype("<i2", copy=False).tobytes())


def resample_linear(samples: np.ndarray, ratio: float) -> np.ndarray:
    if samples.size < 2 or math.isclose(ratio, 1.0, rel_tol=1e-4):
        return samples
    target_length = max(1, int(round(samples.size / ratio)))
    src_x = np.linspace(0.0, 1.0, num=samples.size, endpoint=True)
    dst_x = np.linspace(0.0, 1.0, num=target_length, endpoint=True)
    stretched = np.interp(dst_x, src_x, samples.astype(np.float32))
    return np.clip(stretched, -32768, 32767).astype(np.int16)


def apply_gain(samples: np.ndarray, gain_db: float) -> np.ndarray:
    if math.isclose(gain_db, 0.0, abs_tol=1e-6):
        return samples
    scale = 10 ** (gain_db / 20.0)
    amplified = samples.astype(np.float32) * scale
    return np.clip(amplified, -32768, 32767).astype(np.int16)


def pitch_shift_via_resample(samples: np.ndarray, semitones: float) -> np.ndarray:
    if math.isclose(semitones, 0.0, abs_tol=1e-6):
        return samples
    ratio = 2 ** (semitones / 12.0)
    shifted = resample_linear(samples, ratio)
    return resample_linear(shifted, 1.0 / ratio)


def add_silence(samples: np.ndarray, sample_rate: int, pre_ms: int, post_ms: int) -> np.ndarray:
    pre = np.zeros(max(0, int(sample_rate * (pre_ms / 1000.0))), dtype=np.int16)
    post = np.zeros(max(0, int(sample_rate * (post_ms / 1000.0))), dtype=np.int16)
    return np.concatenate([pre, samples, post])


def normalize_peak(samples: np.ndarray, peak_target: float = 0.92) -> np.ndarray:
    if samples.size == 0:
        return samples
    peak = float(np.max(np.abs(samples)))
    if peak <= 0:
        return samples
    scale = min(1.0, (peak_target * 32767.0) / peak)
    normalized = samples.astype(np.float32) * scale
    return np.clip(normalized, -32768, 32767).astype(np.int16)


def augment_samples(samples: np.ndarray, sample_rate: int, spec: dict[str, float | int | str]) -> np.ndarray:
    output = samples
    output = resample_linear(output, float(spec["speed"]))
    output = pitch_shift_via_resample(output, float(spec["pitch_semitones"]))
    output = apply_gain(output, float(spec["gain_db"]))
    output = add_silence(output, sample_rate, int(spec["pre_silence_ms"]), int(spec["post_silence_ms"]))
    output = normalize_peak(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Create synthetic training variants from the prepared dataset.")
    parser.add_argument("--dataset-dir", type=Path, default=PREPARED_DIR)
    parser.add_argument("--output-dir", type=Path, default=AUGMENTED_DIR)
    parser.add_argument("--preset", choices=sorted(AUGMENTATION_PRESETS.keys()), default="medium")
    parser.add_argument("--include-originals", action="store_true", default=True)
    parser.add_argument("--no-include-originals", dest="include_originals", action="store_false")
    args = parser.parse_args()

    ensure_workspace()
    metadata_path = args.dataset_dir / "metadata.csv"
    if not metadata_path.exists():
        raise SystemExit(f"Missing metadata file: {metadata_path}")

    wav_dir = args.output_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    lines = [line.strip() for line in metadata_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    presets = AUGMENTATION_PRESETS[args.preset]
    output_lines: list[str] = []
    clip_records: list[dict[str, str | float]] = []

    for line in lines:
        clip_id, text = line.split("|", 1)
        source_wav = args.dataset_dir / "wavs" / f"{clip_id}.wav"
        if not source_wav.exists():
            continue
        samples, sample_rate = read_wav_pcm16(source_wav)

        if args.include_originals:
            target = wav_dir / f"{clip_id}.wav"
            if not target.exists():
                write_wav_pcm16(target, samples, sample_rate)
            output_lines.append(f"{clip_id}|{text}")
            clip_records.append({"clip_id": clip_id, "source": str(source_wav), "output": str(target), "text": text, "variant": "original"})

        for spec in presets:
            aug_clip_id = f"{clip_id}__{spec['name']}"
            target = wav_dir / f"{aug_clip_id}.wav"
            augmented = augment_samples(samples, sample_rate, spec)
            write_wav_pcm16(target, augmented, sample_rate)
            output_lines.append(f"{aug_clip_id}|{text}")
            clip_records.append(
                {
                    "clip_id": aug_clip_id,
                    "source": str(source_wav),
                    "output": str(target),
                    "text": text,
                    "variant": str(spec["name"]),
                }
            )

    (args.output_dir / "metadata.csv").write_text("\n".join(output_lines) + ("\n" if output_lines else ""), encoding="utf-8")
    write_json(
        args.output_dir / "augmentation_summary.json",
        {
            "source_dataset": str(args.dataset_dir),
            "preset": args.preset,
            "include_originals": args.include_originals,
            "source_clip_count": len(lines),
            "augmentation_count_per_clip": len(presets),
            "total_output_rows": len(output_lines),
            "clips": clip_records,
        },
    )

    print(f"Wrote augmented dataset to: {args.output_dir}")
    print(f"Rows: {len(output_lines)}")
    print(f"Variants per clip: {len(presets)}")


if __name__ == "__main__":
    main()
