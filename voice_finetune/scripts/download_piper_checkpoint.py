from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


CHECKPOINTS = {
    "en_GB-northern_english_male-medium": {
        "hf_path": "en/en_GB/northern_english_male/medium/epoch=9029-step=2261720.ckpt",
        "size_mb": 807,
    },
    "en_GB-semaine-medium": {
        "hf_path": "en/en_GB/semaine/medium/epoch=8841-step=2112478.ckpt",
        "size_mb": 813,
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Download an official Piper training checkpoint from rhasspy/piper-checkpoints.")
    parser.add_argument(
        "--voice",
        choices=sorted(CHECKPOINTS.keys()),
        default="en_GB-northern_english_male-medium",
        help="Named checkpoint preset to download.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("workspace") / "checkpoints",
        help="Directory to store the checkpoint.",
    )
    args = parser.parse_args()

    checkpoint = CHECKPOINTS[args.voice]
    filename = Path(checkpoint["hf_path"]).name
    out_dir = args.output_dir / args.voice
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename

    url = f"https://huggingface.co/datasets/rhasspy/piper-checkpoints/resolve/main/{checkpoint['hf_path']}"

    if out_path.exists() and out_path.stat().st_size > 0:
        print(f"Checkpoint already exists: {out_path}")
        print(str(out_path))
        return

    print(f"Downloading {args.voice} (~{checkpoint['size_mb']} MB)")
    print(f"Source: {url}")
    subprocess.run(
        [
            "wget",
            "-c",
            "-O",
            str(out_path),
            url,
        ],
        check=True,
    )
    print(f"Saved to: {out_path}")


if __name__ == "__main__":
    main()
