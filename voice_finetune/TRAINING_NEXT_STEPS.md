# Training Next Steps

## Current Dataset Reality

The pipeline is working, but the current approved training set is **not enough for a strong final character model**.

Current approved set:

- 13 clips
- mostly interjections and laughs:
  - `Yes.`
  - `No.`
  - `Hmm.`
  - `Uhh.`
  - `Ho ho ho!`
  - `Shhhhh.`
- almost no sentence-level speech

Practical consequence:

- you can test the full training/export workflow
- you should **not** expect the trained model to speak arbitrary new lines convincingly yet
- the current data is more like a reaction pack than a conversational voice corpus

## Recommended Immediate Action

Before spending GPU time on fine-tuning, improve the dataset:

1. Add more spoken character lines
- short and medium spoken sentences are the priority
- keep laughs/interjections, but they should be a minority of the dataset

2. Aim for at least:
- bare minimum: `5-10 minutes` of clean speech
- better: `20+ minutes`

3. Prefer clips that contain:
- full words and short sentences
- natural pauses
- the target cadence and lazy/grumpy delivery
- as little background/effect noise as possible

## Training Environment

The light prep venv in `voice_finetune/.venv` is for:

- inspection
- manifest creation
- transcript review
- WAV preparation
- train/val split

The actual Piper training step can now be run without Docker in a separate Python 3.10 environment.

Verified no-Docker route on this machine:

- standalone Python `3.10`
- separate training venv outside `/mnt/c`
- `piper_train` installed from `vendor/piper/src/python`
- `piper-phonemize` installed from its GitHub wheel
- custom `text_en` phoneme mode to avoid the missing `espeak-ng` dependency

Use:

```bash
cd "/mnt/c/Users/ro22332/OneDrive - University of Bristol/MscR/VS Code/GitHub/Talking_Ben/voice_finetune"
chmod +x setup_training_wsl_nodocker.sh
./setup_training_wsl_nodocker.sh
source ~/talking-ben-train310-std/bin/activate
```

## Verified Preprocess Flow

This preprocess route was verified:

```bash
python scripts/train_piper.py \
  --phoneme-mode text_en \
  --training-dir workspace/training_text_en \
  --base-checkpoint /path/to/base_voice.ckpt \
  --preprocess-only
```

Why `text_en`:

- avoids `espeak-ng`, which is not installed on this machine
- works with the current WSL constraints
- is good enough to validate the full local training path

## Training Command

After preprocess succeeds and you have a compatible base checkpoint:

```bash
python scripts/train_piper.py \
  --phoneme-mode text_en \
  --training-dir workspace/training_text_en \
  --base-checkpoint /path/to/base_voice.ckpt \
  --accelerator gpu \
  --devices 1 \
  --batch-size 8 \
  --max-epochs 500
```

## Export

```bash
python scripts/export_piper.py \
  --checkpoint workspace/training_text_en/lightning_logs/version_0/checkpoints/last.ckpt \
  --output-dir workspace/exports
```

## Recommended Conservative Training Settings

Because the dataset is tiny, start conservatively:

- `--batch-size 4` or `8`
- `--validation-split 0.0`
- `--num-test-examples 0`
- `--max_epochs 500-1000`

This is only for workflow validation.

## What I Recommend Next

Priority order:

1. expand the dataset with real spoken lines
2. keep using the current pipeline to curate and prepare data
3. use the no-Docker Python 3.10 training environment after the speech set is stronger
