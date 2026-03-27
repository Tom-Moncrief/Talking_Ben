from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate speech from an exported Piper model.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=False)
    parser.add_argument("--piper-exe", type=Path, default=None)
    parser.add_argument("--text", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--length-scale", type=float, default=1.08)
    parser.add_argument("--noise-scale", type=float, default=0.5)
    parser.add_argument("--noise-w", type=float, default=0.7)
    parser.add_argument("--sentence-silence", type=float, default=0.22)
    args = parser.parse_args()

    piper = args.piper_exe or (Path(shutil.which("piper")) if shutil.which("piper") else None)
    if piper is None:
        raise SystemExit("Piper executable not found. Pass --piper-exe or add piper to PATH.")

    cmd = [
        str(piper),
        "--model",
        str(args.model),
        "--output_file",
        str(args.output),
        "--length_scale",
        str(args.length_scale),
        "--noise_scale",
        str(args.noise_scale),
        "--noise_w",
        str(args.noise_w),
        "--sentence_silence",
        str(args.sentence_silence),
    ]
    if args.config:
        cmd.extend(["--config", str(args.config)])

    subprocess.run(cmd, input=args.text, text=True, check=True)
    print(f"Wrote: {args.output}")


if __name__ == "__main__":
    main()
