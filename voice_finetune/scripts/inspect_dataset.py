from __future__ import annotations

import argparse
from pathlib import Path

from common import MANIFEST_DIR, SOURCE_AUDIO_DIR, classify_file, ensure_workspace, list_audio_files, summarize_dataset, write_csv, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect the source character audio dataset.")
    parser.add_argument("--input-dir", type=Path, default=SOURCE_AUDIO_DIR)
    args = parser.parse_args()

    ensure_workspace()
    files = list_audio_files(args.input_dir)
    summary = summarize_dataset(files)

    rows = []
    for path in files:
        rows.append(
            {
                "filename": path.name,
                "extension": path.suffix.lower(),
                "category": classify_file(path),
                "size_bytes": path.stat().st_size,
            }
        )

    write_json(MANIFEST_DIR / "dataset_summary.json", summary)
    write_csv(MANIFEST_DIR / "dataset_inventory.csv", rows, ["filename", "extension", "category", "size_bytes"])

    print("Dataset summary")
    print(f"  input_dir: {args.input_dir}")
    print(f"  file_count: {summary['file_count']}")
    print(f"  formats: {summary['extensions']}")
    print(f"  total_megabytes: {summary['total_megabytes']}")
    if summary["total_seconds"] is not None:
        print(f"  total_seconds: {summary['total_seconds']}")
        print(f"  average_seconds: {summary['average_seconds']}")
    else:
        print("  total_seconds: unavailable (install mutagen or ffprobe for duration metadata)")
    print(f"  category_counts: {summary['category_counts']}")
    print()
    print("Output files")
    print(f"  {MANIFEST_DIR / 'dataset_summary.json'}")
    print(f"  {MANIFEST_DIR / 'dataset_inventory.csv'}")


if __name__ == "__main__":
    main()
