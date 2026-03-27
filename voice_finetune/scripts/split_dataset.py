from __future__ import annotations

import argparse
import random
from pathlib import Path

from common import PREPARED_DIR, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Create train/validation splits from prepared metadata.")
    parser.add_argument("--dataset-dir", type=Path, default=PREPARED_DIR)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    metadata = args.dataset_dir / "metadata.csv"
    if not metadata.exists():
        raise SystemExit(f"Missing metadata file: {metadata}")

    lines = [line.strip() for line in metadata.read_text(encoding="utf-8").splitlines() if line.strip()]
    random.Random(args.seed).shuffle(lines)
    val_count = max(1, int(len(lines) * args.val_ratio)) if len(lines) > 3 else max(0, len(lines) // 4)
    val_lines = lines[:val_count]
    train_lines = lines[val_count:]

    (args.dataset_dir / "metadata_train.csv").write_text("\n".join(train_lines) + ("\n" if train_lines else ""), encoding="utf-8")
    (args.dataset_dir / "metadata_val.csv").write_text("\n".join(val_lines) + ("\n" if val_lines else ""), encoding="utf-8")
    write_json(
        args.dataset_dir / "split_summary.json",
        {
            "train_count": len(train_lines),
            "val_count": len(val_lines),
            "val_ratio": args.val_ratio,
            "seed": args.seed,
        },
    )

    print(f"Train rows: {len(train_lines)}")
    print(f"Validation rows: {len(val_lines)}")


if __name__ == "__main__":
    main()
