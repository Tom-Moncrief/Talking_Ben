from __future__ import annotations

import argparse
import shutil
import wave
from pathlib import Path

import av
import numpy as np

from common import MANIFEST_DIR, PREPARED_DIR, boolish, choose_reference_rows, ensure_workspace, read_csv, write_json


def load_audio_mono_pcm16(source: Path, sample_rate: int) -> np.ndarray:
    container = av.open(str(source))
    stream = next((candidate for candidate in container.streams if candidate.type == "audio"), None)
    if stream is None:
        raise RuntimeError(f"No audio stream found in {source}")

    resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=sample_rate)
    chunks: list[np.ndarray] = []

    for frame in container.decode(stream):
        resampled = resampler.resample(frame)
        if resampled is None:
            continue
        frames = resampled if isinstance(resampled, list) else [resampled]
        for item in frames:
            chunk = item.to_ndarray()
            if chunk.ndim == 2:
                chunk = chunk[0]
            chunks.append(chunk.astype(np.int16, copy=False))

    flushed = resampler.resample(None)
    if flushed is not None:
        frames = flushed if isinstance(flushed, list) else [flushed]
        for item in frames:
            chunk = item.to_ndarray()
            if chunk.ndim == 2:
                chunk = chunk[0]
            chunks.append(chunk.astype(np.int16, copy=False))

    if not chunks:
        return np.zeros(0, dtype=np.int16)

    return np.concatenate(chunks)


def normalize_pcm16(samples: np.ndarray) -> np.ndarray:
    if samples.size == 0:
        return samples
    peak = int(np.max(np.abs(samples)))
    if peak <= 0:
        return samples
    scale = min(1.0, (0.92 * 32767.0) / peak)
    normalized = np.clip(samples.astype(np.float32) * scale, -32768, 32767)
    return normalized.astype(np.int16)


def trim_silence_pcm16(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    if samples.size == 0:
        return samples

    peak = int(np.max(np.abs(samples)))
    if peak <= 0:
        return samples

    threshold = max(400, int(peak * 0.035))
    active = np.flatnonzero(np.abs(samples) > threshold)
    if active.size == 0:
        return samples

    pad = int(sample_rate * 0.12)
    start = max(0, int(active[0]) - pad)
    end = min(samples.size, int(active[-1]) + pad)
    return samples[start:end]


def write_wav_pcm16(target: Path, samples: np.ndarray, sample_rate: int) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(target), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(samples.astype("<i2", copy=False).tobytes())


def clean_audio(source: Path, target: Path, sample_rate: int, trim_silence: bool) -> float:
    samples = load_audio_mono_pcm16(source, sample_rate)
    samples = normalize_pcm16(samples)
    if trim_silence:
        samples = trim_silence_pcm16(samples, sample_rate)
    write_wav_pcm16(target, samples, sample_rate)
    return float(samples.size) / float(sample_rate)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert approved manifest rows into a Piper-ready dataset.")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_DIR / "manifest.csv")
    parser.add_argument("--output-dir", type=Path, default=PREPARED_DIR)
    parser.add_argument("--sample-rate", type=int, default=22050)
    parser.add_argument("--trim-silence", action="store_true")
    args = parser.parse_args()

    ensure_workspace()
    wav_dir = args.output_dir / "wavs"
    refs_dir = args.output_dir / "references"
    metadata_path = args.output_dir / "metadata.csv"
    wav_dir.mkdir(parents=True, exist_ok=True)
    refs_dir.mkdir(parents=True, exist_ok=True)

    rows = read_csv(args.manifest)
    approved = []
    metadata_lines = []
    for row in rows:
        if not boolish(row.get("use_for_training")):
            continue
        text = row.get("transcript_final", "").strip() or row.get("transcript_asr", "").strip() or row.get("transcript_guess", "").strip()
        if not text:
            continue
        source = Path(row["source_path"])
        if not source.exists():
            continue
        clip_id = row["clip_id"]
        output_wav = wav_dir / f"{clip_id}.wav"
        duration_s = clean_audio(source, output_wav, args.sample_rate, args.trim_silence)
        approved.append(
            {
                "clip_id": clip_id,
                "source_path": str(source),
                "wav_path": str(output_wav),
                "text": text,
                "duration_s": round(duration_s, 3),
            }
        )
        metadata_lines.append(f"{clip_id}|{text}")

    metadata_path.write_text("\n".join(metadata_lines) + ("\n" if metadata_lines else ""), encoding="utf-8")

    for row in choose_reference_rows(rows, limit=8):
        source = Path(row["source_path"])
        if source.exists():
            shutil.copy2(source, refs_dir / source.name)

    write_json(
        args.output_dir / "prepared_summary.json",
        {
            "approved_clip_count": len(approved),
            "sample_rate": args.sample_rate,
            "trim_silence": args.trim_silence,
            "metadata_path": str(metadata_path),
            "references_dir": str(refs_dir),
            "clips": approved,
        },
    )

    print(f"Wrote dataset to: {args.output_dir}")
    print(f"Metadata: {metadata_path}")
    print(f"Approved clips: {len(approved)}")


if __name__ == "__main__":
    main()
