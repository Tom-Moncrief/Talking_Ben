from __future__ import annotations

import argparse
from pathlib import Path

from tqdm import tqdm

from common import MANIFEST_DIR, SOURCE_AUDIO_DIR, boolish, classify_file, read_csv, write_csv

try:
    from faster_whisper import WhisperModel
except Exception as exc:  # pragma: no cover
    WhisperModel = None
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


def main() -> None:
    parser = argparse.ArgumentParser(description="Fill missing transcript candidates with ASR.")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_DIR / "manifest.csv")
    parser.add_argument("--model", default="small")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--compute-type", default="float16")
    args = parser.parse_args()

    if WhisperModel is None:
        raise SystemExit(f"faster-whisper is not installed: {IMPORT_ERROR}")

    rows = read_csv(args.manifest)
    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)

    for row in tqdm(rows, desc="ASR"):
        if row.get("transcript_final", "").strip():
            continue
        category = row.get("category") or classify_file(Path(row["filename"]))
        if category not in {"speech_candidate", "vocal_noise", "unclear"}:
            continue
        source = Path(row.get("source_path") or (SOURCE_AUDIO_DIR / row["filename"]))
        if not source.exists():
            row["notes"] = (row.get("notes", "") + " missing_source").strip()
            continue
        segments, _ = model.transcribe(str(source), vad_filter=True)
        text = " ".join(segment.text.strip() for segment in segments).strip()
        row["transcript_asr"] = text
        if not row.get("transcript_final", "").strip() and text:
            row["transcript_final"] = text
            if category != "speech_candidate":
                row["use_for_training"] = "0"

    write_csv(args.manifest, rows, list(rows[0].keys()) if rows else [])
    print(f"Updated manifest: {args.manifest}")
    print("Manually review transcript_final afterward. ASR on non-lexical clips will often be wrong.")


if __name__ == "__main__":
    main()
