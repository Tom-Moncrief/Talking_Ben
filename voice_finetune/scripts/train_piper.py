from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from common import PREPARED_DIR, TRAINING_DIR, ensure_workspace


def run(cmd: list[str]) -> None:
    print("Running:")
    print(" ", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Wrapper for Piper preprocess + fine-tune commands.")
    parser.add_argument("--dataset-dir", type=Path, default=PREPARED_DIR)
    parser.add_argument("--training-dir", type=Path, default=TRAINING_DIR)
    parser.add_argument("--language", default="en-gb")
    parser.add_argument("--phoneme-mode", choices=("espeak", "text_en"), default="espeak")
    parser.add_argument("--sample-rate", type=int, default=22050)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--validation-split", type=float, default=0.1)
    parser.add_argument("--max-epochs", type=int, default=1500)
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--accelerator", default="gpu")
    parser.add_argument("--precision", default="32")
    parser.add_argument("--preprocess-only", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    args = parser.parse_args()

    ensure_workspace()
    args.training_dir.mkdir(parents=True, exist_ok=True)

    if not args.train_only:
        preprocess_module = "piper_train.preprocess" if args.phoneme_mode == "espeak" else "scripts.preprocess_piper_text_english"
        preprocess_language = args.language if args.phoneme_mode == "espeak" else "en-custom"
        run(
            [
                sys.executable,
                "-m",
                preprocess_module,
                "--language",
                preprocess_language,
                "--input-dir",
                str(args.dataset_dir),
                "--output-dir",
                str(args.training_dir),
                "--dataset-format",
                "ljspeech",
                "--single-speaker",
                "--sample-rate",
                str(args.sample_rate),
                "--phoneme-type",
                "espeak" if args.phoneme_mode == "espeak" else "text",
                "--max-workers",
                "1",
            ]
        )

    if args.preprocess_only:
        return

    run(
        [
            sys.executable,
            "-m",
            "scripts.piper_train_finetune",
            "--dataset-dir",
            str(args.training_dir),
            "--accelerator",
            args.accelerator,
            "--devices",
            str(args.devices),
            "--batch-size",
            str(args.batch_size),
            "--validation-split",
            str(args.validation_split),
            "--num-test-examples",
            "0",
            "--max_epochs",
            str(args.max_epochs),
            "--init-from-checkpoint",
            str(args.base_checkpoint),
            "--checkpoint-epochs",
            "1",
            "--precision",
            args.precision,
        ]
    )


if __name__ == "__main__":
    main()
