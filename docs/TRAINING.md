# Training and data preparation

`train.py` is a thin wrapper around the official OmniVoice training pipeline. It does
**not** reimplement tokenization or training: it validates your data, generates configs and
calls the official scripts/modules.

> Training is **not** exposed in the Gradio app. It is a long-running GPU job and is better
> run from a terminal or a dedicated notebook session.

## Requirements

- A CUDA GPU (LoRA can run on one GPU; full fine-tuning wants several).
- `accelerate` and, for LoRA, `peft`:

  ```bash
  pip install accelerate
  pip install "omnivoice[lora]"
  ```

- Disk space for token shards and checkpoints.
- Audio: clean, single-speaker clips for a character voice; 24 kHz is the target rate.

Check your environment first:

```bash
python train.py check
```

## 1. Prepare the data

Input JSONL, one object per line:

```json
{"id": "sample_001", "audio_path": "/data/audio/001.wav", "text": "Hello world", "language_id": "en"}
{"id": "sample_002", "audio_path": "/data/audio/002.wav", "text": "Second line.", "language_id": "en"}
```

Then tokenize and build the data config:

```bash
python train.py prepare \
    --input data/character.jsonl \
    --output-dir data/tokens \
    --dev-ratio 0.05 \
    --nj-per-gpu 1 \
    --gpus 0
```

What it does:

1. Validates every row (requires `audio_path` and `text`).
2. Splits train/dev (or uses `--dev-jsonl`).
3. Writes `data/tokens/manifests/train.jsonl` and `dev.jsonl`.
4. Calls `omnivoice.scripts.extract_audio_tokens` for each split.
5. Writes `data/tokens/data_config.json`.

Output layout:

```text
data/tokens/
├── manifests/
│   ├── train.jsonl
│   └── dev.jsonl
├── train/
│   ├── audios/shard-000000.tar
│   ├── txts/shard-000000.jsonl
│   └── data.lst
├── dev/...
└── data_config.json
```

Add `--dry-run` to see the tokenizer commands without running them.

`--gpus` sets `CUDA_VISIBLE_DEVICES` for token extraction; `--nj-per-gpu` controls how many
workers run on each visible GPU.

## 2. LoRA fine-tuning (recommended)

```bash
python train.py lora \
    --data-config data/tokens/data_config.json \
    --output-dir exp/character_lora \
    --gpus 0 \
    --steps 2000
```

Tunable flags: `--lora-r`, `--lora-alpha`, `--lora-dropout`, `--learning-rate`, `--attn`
(`sdpa` or `flex_attention`), `--save-steps`, `--keep-last-n`, `--resume`.

The generated `exp/character_lora/train_config.json` is a normal OmniVoice training config.
Only a small adapter is trainable (~3–5% of parameters).

## 3. Full fine-tuning (optional)

```bash
python train.py full \
    --data-config data/tokens/data_config.json \
    --output-dir exp/character_full \
    --gpus 0,1 \
    --steps 5000
```

Full fine-tuning updates all weights and writes full-size checkpoints. Use it for larger
datasets or new languages; LoRA is usually enough for a single character voice.

## 4. Resume

Pass the checkpoint directory:

```bash
python train.py lora \
    --data-config data/tokens/data_config.json \
    --output-dir exp/character_lora \
    --resume exp/character_lora/checkpoint-1000
```

Keep `--base-model`, `--lora-r`, `--lora-alpha` and the config template unchanged across a
resume, otherwise the optimizer state will not match.

## 5. Monitor

```bash
tensorboard --logdir exp/character_lora/tensorboard
```

## 6. Use the adapter

LoRA checkpoints can be used directly from the app:

- **Apply LoRA** in *Engine / System → LoRA adapter*, or
- **Merge LoRA** to write a standalone checkpoint, then load it with
  *Model id or local checkpoint path*.

Evaluate generated audio with `evaluate.py`:

```bash
python evaluate.py --manifest my_eval.jsonl --wav-dir outputs --out-dir eval_report
```

## Notes and troubleshooting

| Problem | Fix |
|---|---|
| `accelerate` not found | `pip install accelerate` |
| `peft` not found | `pip install "omnivoice[lora]"` |
| `flex_attention` unsupported | Use `--attn sdpa` (the default) |
| CUDA OOM | Lower `batch_tokens`, use one GPU, or train with LoRA |
| Tokenization is slow | Increase `--nj-per-gpu` if VRAM allows |
| Checkpoints are huge | Full fine-tuning writes full model state; use LoRA or lower `--keep-last-n` |
| Loss does not move | Check the `trainable params` line; verify `use_lora: true` |

Data quality matters more than quantity. Remove music, SFX, clipping and long silences, and
make sure every transcript matches its audio.
