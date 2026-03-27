from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint

from piper_train.vits.lightning import VitsModel


LOGGER = logging.getLogger("piper_train_finetune")


def load_matching_state_dict(model: torch.nn.Module, saved_state_dict: dict[str, torch.Tensor], prefix: str) -> None:
    current = model.state_dict()
    merged: dict[str, torch.Tensor] = {}
    loaded = 0
    skipped = 0

    for key, value in current.items():
        saved_value = saved_state_dict.get(key)
        if (saved_value is not None) and (tuple(saved_value.shape) == tuple(value.shape)):
            merged[key] = saved_value
            loaded += 1
        else:
            merged[key] = value
            skipped += 1
            if saved_value is not None:
                LOGGER.debug("%s shape mismatch for %s: checkpoint=%s current=%s", prefix, key, tuple(saved_value.shape), tuple(value.shape))
            else:
                LOGGER.debug("%s missing key: %s", prefix, key)

    model.load_state_dict(merged)
    LOGGER.info("%s loaded %s tensors, kept %s current tensors", prefix, loaded, skipped)


def main() -> None:
    logging.basicConfig(level=logging.DEBUG)

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", required=True, help="Path to pre-processed dataset directory")
    parser.add_argument("--checkpoint-epochs", type=int, help="Save checkpoint every N epochs")
    parser.add_argument("--quality", default="medium", choices=("x-low", "medium", "high"))
    parser.add_argument("--init-from-checkpoint", required=True, help="Checkpoint to initialize model weights from")
    Trainer.add_argparse_args(parser)
    VitsModel.add_model_specific_args(parser)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    LOGGER.debug(args)

    args.dataset_dir = Path(args.dataset_dir)
    args.init_from_checkpoint = Path(args.init_from_checkpoint)
    if not args.default_root_dir:
        args.default_root_dir = args.dataset_dir

    torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)

    config_path = args.dataset_dir / "config.json"
    dataset_path = args.dataset_dir / "dataset.jsonl"

    with open(config_path, "r", encoding="utf-8") as config_file:
        config = json.load(config_file)
        num_symbols = int(config["num_symbols"])
        num_speakers = int(config["num_speakers"])
        sample_rate = int(config["audio"]["sample_rate"])

    trainer = Trainer.from_argparse_args(args)
    if args.checkpoint_epochs is not None:
        trainer.callbacks = [ModelCheckpoint(every_n_epochs=args.checkpoint_epochs)]
        LOGGER.debug("Checkpoints will be saved every %s epoch(s)", args.checkpoint_epochs)

    dict_args = vars(args)
    if args.quality == "x-low":
        dict_args["hidden_channels"] = 96
        dict_args["inter_channels"] = 96
        dict_args["filter_channels"] = 384
    elif args.quality == "high":
        dict_args["resblock"] = "1"
        dict_args["resblock_kernel_sizes"] = (3, 7, 11)
        dict_args["resblock_dilation_sizes"] = ((1, 3, 5), (1, 3, 5), (1, 3, 5))
        dict_args["upsample_rates"] = (8, 8, 2, 2)
        dict_args["upsample_initial_channel"] = 512
        dict_args["upsample_kernel_sizes"] = (16, 16, 4, 4)

    dict_args.pop("resume_from_checkpoint", None)

    model = VitsModel(
        num_symbols=num_symbols,
        num_speakers=num_speakers,
        sample_rate=sample_rate,
        dataset=[dataset_path],
        **dict_args,
    )

    LOGGER.info("Initializing weights from %s", args.init_from_checkpoint)
    checkpoint = torch.load(args.init_from_checkpoint, map_location="cpu", weights_only=False)
    state_dict = checkpoint["state_dict"]

    generator_state = {key.removeprefix("model_g."): value for key, value in state_dict.items() if key.startswith("model_g.")}
    discriminator_state = {key.removeprefix("model_d."): value for key, value in state_dict.items() if key.startswith("model_d.")}

    load_matching_state_dict(model.model_g, generator_state, "model_g")
    load_matching_state_dict(model.model_d, discriminator_state, "model_d")

    trainer.fit(model)


if __name__ == "__main__":
    main()
