from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from common import EXPORTS_DIR, TRAINING_DIR, ensure_workspace


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a trained Piper checkpoint to ONNX.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--training-dir", type=Path, default=TRAINING_DIR)
    parser.add_argument("--output-prefix", type=Path, default=EXPORTS_DIR / "ben_character")
    args = parser.parse_args()

    ensure_workspace()
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)

    onnx_path = args.output_prefix.with_suffix(".onnx")
    config_src = args.training_dir / "config.json"
    config_dst = Path(f"{onnx_path}.json")

    subprocess.run(
        [
            sys.executable,
            "-m",
            "piper_train.export_onnx",
            str(args.checkpoint),
            str(onnx_path),
        ],
        check=True,
    )

    if not config_src.exists():
        raise SystemExit(f"Missing training config: {config_src}")
    shutil.copy2(config_src, config_dst)

    print(f"Exported model: {onnx_path}")
    print(f"Exported config: {config_dst}")


if __name__ == "__main__":
    main()
