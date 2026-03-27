from __future__ import annotations

import argparse
from pathlib import Path

from common import (
    MANIFEST_DIR,
    SOURCE_AUDIO_DIR,
    classify_file,
    duration_seconds,
    ensure_workspace,
    list_audio_files,
    transcript_guess,
    write_csv,
)


def default_use_for_training(category: str, guess: str) -> bool:
    return category == "speech_candidate" and bool(guess)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a transcript review manifest from source character audio.")
    parser.add_argument("--input-dir", type=Path, default=SOURCE_AUDIO_DIR)
    parser.add_argument("--output", type=Path, default=MANIFEST_DIR / "manifest.csv")
    args = parser.parse_args()

    ensure_workspace()
    rows = []
    for idx, path in enumerate(list_audio_files(args.input_dir), start=1):
        category = classify_file(path)
        guess = transcript_guess(path)
        rows.append(
            {
                "clip_id": f"ben_{idx:04d}",
                "filename": path.name,
                "source_path": str(path),
                "category": category,
                "duration_s": "" if duration_seconds(path) is None else f"{duration_seconds(path):.3f}",
                "transcript_guess": guess,
                "transcript_asr": "",
                "transcript_final": guess,
                "use_for_training": "1" if default_use_for_training(category, guess) else "0",
                "notes": "",
            }
        )

    write_csv(
        args.output,
        rows,
        [
            "clip_id",
            "filename",
            "source_path",
            "category",
            "duration_s",
            "transcript_guess",
            "transcript_asr",
            "transcript_final",
            "use_for_training",
            "notes",
        ],
    )

    print(f"Wrote manifest: {args.output}")
    print("Next step: manually review transcript_final and use_for_training before preprocessing.")


if __name__ == "__main__":
    main()
