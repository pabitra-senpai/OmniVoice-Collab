#!/usr/bin/env python3
"""Data preparation and fine-tuning helpers for OmniVoice.

Subcommands
    prepare   Validate a JSONL manifest, split train/dev, extract audio tokens
              and write a data_config.json.
    lora      Launch LoRA fine-tuning with accelerate.
    full      Launch full fine-tuning with accelerate.
    check     Report GPU and dependency availability.

Every command supports ``--dry-run``: it writes the generated configs and
prints the exact commands without running anything.

Examples
    python train.py prepare --input data/train.jsonl \
        --output-dir data/tokens --dev-ratio 0.05 --nj-per-gpu 1

    python train.py lora --data-config data/tokens/data_config.json \
        --output-dir exp/omnivoice_lora --gpus 0 --steps 2000

    python train.py full --data-config data/tokens/data_config.json \
        --output-dir exp/omnivoice_full --gpus 0,1 --steps 5000

    python train.py check

Input JSONL (one object per line):
    {"id": "sample_001", "audio_path": "/data/audio/001.wav",
     "text": "Hello world", "language_id": "en"}
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_TOKENIZER = "bosonai/higgs-audio-v2-tokenizer"
DEFAULT_BASE_MODEL = "k2-fsa/OmniVoice"
DEFAULT_LORA_CONFIG = REPO_ROOT / "configs" / "train_config_finetune_lora.json"
DEFAULT_FULL_CONFIG = REPO_ROOT / "configs" / "train_config_finetune_full.json"


# --------------------------------------------------------------------------- #
# Manifest handling
# --------------------------------------------------------------------------- #
def load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{line_no}: invalid JSON ({exc})") from exc
            if not isinstance(row, dict):
                raise SystemExit(f"{path}:{line_no}: expected a JSON object")
            rows.append(row)
    return rows


def normalize_rows(rows: list[dict], strict_audio: bool = False):
    warnings = []
    normalized = []
    for index, row in enumerate(rows, 1):
        audio_path = row.get("audio_path") or row.get("audio")
        text = row.get("text")
        if not audio_path:
            raise SystemExit(f"Row {index}: missing 'audio_path'")
        if text is None:
            raise SystemExit(f"Row {index}: missing 'text'")
        item = {
            "id": str(row.get("id") or f"sample_{index:04d}"),
            "audio_path": str(audio_path),
            "text": str(text),
        }
        if row.get("language_id"):
            item["language_id"] = str(row["language_id"])
        if not os.path.exists(item["audio_path"]):
            message = f"Row {index}: audio not found: {item['audio_path']}"
            if strict_audio:
                raise SystemExit(message)
            warnings.append(message)
        normalized.append(item)
    return normalized, warnings


def split_rows(rows: list[dict], dev_ratio: float, seed: int):
    if dev_ratio <= 0 or len(rows) < 2:
        return rows, []
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    dev_count = max(1, int(round(len(shuffled) * dev_ratio)))
    dev_count = min(dev_count, len(shuffled) - 1)
    return shuffled[dev_count:], shuffled[:dev_count]


def write_jsonl(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_data_config(output_dir: str, splits: list[str], language_id: str | None) -> str:
    config = {}
    for split in splits:
        manifest = os.path.join(output_dir, split, "data.lst")
        entry = {"manifest_path": [manifest]}
        if language_id:
            entry["language_id"] = language_id
        config[split] = [entry]
    path = os.path.join(output_dir, "data_config.json")
    os.makedirs(output_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)
        handle.write("\n")
    return path


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #
def tokenize_command(
    input_jsonl: str,
    output_dir: str,
    split: str,
    tokenizer: str,
    nj_per_gpu: int,
    samples_per_shard: int,
    min_length: str,
    max_length: str,
    skip_errors: bool,
) -> list[str]:
    command = [
        sys.executable, "-m", "omnivoice.scripts.extract_audio_tokens",
        "--input_jsonl", input_jsonl,
        "--tar_output_pattern", os.path.join(output_dir, split, "audios", "shard-%06d.tar"),
        "--jsonl_output_pattern", os.path.join(output_dir, split, "txts", "shard-%06d.jsonl"),
        "--tokenizer_path", tokenizer,
        "--nj_per_gpu", str(nj_per_gpu),
        "--samples_per_shard", str(samples_per_shard),
        "--min_length", str(min_length),
        "--max_length", str(max_length),
        "--shuffle", "True",
    ]
    if skip_errors:
        command.append("--skip_errors")
    return command


def run_prepare(args) -> int:
    rows = load_jsonl(args.input)
    if not rows:
        raise SystemExit("The input manifest is empty.")

    if args.dev_jsonl:
        train_rows = rows
        dev_rows = load_jsonl(args.dev_jsonl)
    else:
        train_rows, dev_rows = split_rows(rows, args.dev_ratio, args.seed)

    train_rows, train_warnings = normalize_rows(train_rows, args.strict_audio)
    dev_rows, dev_warnings = normalize_rows(dev_rows, args.strict_audio) if dev_rows else ([], [])
    warnings = train_warnings + dev_warnings

    if not train_rows:
        raise SystemExit("No training rows after validation.")

    manifest_dir = os.path.join(args.output_dir, "manifests")
    train_jsonl = os.path.join(manifest_dir, "train.jsonl")
    write_jsonl(train_jsonl, train_rows)

    splits = ["train"]
    commands = [
        tokenize_command(
            train_jsonl, args.output_dir, "train", args.tokenizer,
            args.nj_per_gpu, args.samples_per_shard,
            args.min_length, args.max_length, args.skip_errors,
        )
    ]

    if dev_rows:
        dev_jsonl = os.path.join(manifest_dir, "dev.jsonl")
        write_jsonl(dev_jsonl, dev_rows)
        splits.append("dev")
        commands.append(
            tokenize_command(
                dev_jsonl, args.output_dir, "dev", args.tokenizer,
                args.nj_per_gpu, args.samples_per_shard,
                args.min_length, args.max_length, args.skip_errors,
            )
        )

    data_config = write_data_config(args.output_dir, splits, args.language_id)

    print(f"Train samples : {len(train_rows)}")
    print(f"Dev samples   : {len(dev_rows)}")
    print(f"Data config   : {data_config}")
    if warnings:
        print(f"Warnings      : {len(warnings)}")
        for message in warnings[:5]:
            print(f"  - {message}")
        if len(warnings) > 5:
            print(f"  ... and {len(warnings) - 5} more")

    for command in commands:
        print("\n$ " + " ".join(command))
        if args.dry_run:
            continue
        env = os.environ.copy()
        if args.gpus:
            env["CUDA_VISIBLE_DEVICES"] = args.gpus
        completed = subprocess.run(command, check=False, env=env)
        if completed.returncode != 0:
            print(f"Command failed with exit code {completed.returncode}.")
            return completed.returncode

    if args.dry_run:
        print("\nDry run: no tokenization was executed.")
    else:
        print("\nTokenization finished.")
    return 0


def build_train_config(args, use_lora: bool) -> str:
    template = args.train_config
    if not template:
        template = str(DEFAULT_LORA_CONFIG if use_lora else DEFAULT_FULL_CONFIG)
    with open(template, "r", encoding="utf-8") as handle:
        config = json.load(handle)

    config["init_from_checkpoint"] = args.base_model
    config["steps"] = int(args.steps)
    config["learning_rate"] = float(args.learning_rate)
    config["save_steps"] = int(args.save_steps)
    config["keep_last_n_checkpoints"] = int(args.keep_last_n)
    config["attn_implementation"] = args.attn
    if args.resume:
        config["resume_from_checkpoint"] = args.resume
    else:
        config.setdefault("resume_from_checkpoint", None)

    if use_lora:
        config["use_lora"] = True
        config["lora_r"] = int(args.lora_r)
        config["lora_alpha"] = int(args.lora_alpha)
        config["lora_dropout"] = float(args.lora_dropout)
    else:
        config.pop("use_lora", None)
        for key in (
            "lora_r", "lora_alpha", "lora_dropout", "lora_bias",
            "lora_target_modules", "lora_modules_to_save",
        ):
            config.pop(key, None)

    os.makedirs(args.output_dir, exist_ok=True)
    path = os.path.join(args.output_dir, "train_config.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=4)
        handle.write("\n")
    return path


def launch_command(train_config: str, data_config: str, output_dir: str, args) -> list[str]:
    gpu_ids = args.gpus
    num_processes = args.num_processes
    if num_processes is None:
        num_processes = len([part for part in gpu_ids.split(",") if part.strip()])
    return [
        "accelerate", "launch",
        "--gpu_ids", gpu_ids,
        "--num_processes", str(num_processes),
        "-m", "omnivoice.cli.train",
        "--train_config", train_config,
        "--data_config", data_config,
        "--output_dir", output_dir,
    ]


def run_training(args, use_lora: bool) -> int:
    if not os.path.exists(args.data_config):
        raise SystemExit(f"Data config not found: {args.data_config}")

    train_config = build_train_config(args, use_lora)
    command = launch_command(train_config, args.data_config, args.output_dir, args)

    print(f"Train config : {train_config}")
    print(f"Data config  : {args.data_config}")
    print(f"Output dir   : {args.output_dir}")
    print("\n$ " + " ".join(command))
    if args.dry_run:
        print("\nDry run: training was not started.")
        return 0

    if shutil.which("accelerate") is None:
        raise SystemExit(
            "accelerate is not installed. Install it with: pip install accelerate"
        )

    completed = subprocess.run(command, check=False)
    return completed.returncode


def run_check(_args) -> int:
    print(f"Python      : {sys.version.split()[0]}")
    try:
        import torch

        print(f"PyTorch     : {torch.__version__}")
        cuda = torch.cuda.is_available()
        print(f"CUDA        : {'yes' if cuda else 'no'}")
        if cuda:
            print(f"GPU count   : {torch.cuda.device_count()}")
            for index in range(torch.cuda.device_count()):
                print(f"  - cuda:{index} {torch.cuda.get_device_name(index)}")
    except Exception as exc:  # noqa: BLE001
        print(f"PyTorch     : not available ({exc})")

    for name in ("accelerate", "peft", "omnivoice", "soundfile"):
        try:
            module = __import__(name)
            version = getattr(module, "__version__", "?")
            print(f"{name:<12}: {version}")
        except Exception:  # noqa: BLE001
            print(f"{name:<12}: not installed")

    print(f"accelerate  : {'found' if shutil.which('accelerate') else 'missing'}")
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def add_common_train_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-config", required=True, help="data_config.json from prepare")
    parser.add_argument("--output-dir", required=True, help="checkpoint output directory")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL, help="base checkpoint")
    parser.add_argument("--train-config", default=None, help="custom training config template")
    parser.add_argument("--steps", type=int, default=5000, help="total training steps")
    parser.add_argument("--learning-rate", type=float, default=None, help="override learning rate")
    parser.add_argument("--save-steps", type=int, default=500, help="checkpoint interval")
    parser.add_argument("--keep-last-n", type=int, default=-1, help="-1 keeps every checkpoint")
    parser.add_argument("--attn", choices=["sdpa", "flex_attention"], default="sdpa")
    parser.add_argument("--resume", default=None, help="resume from a checkpoint directory")
    parser.add_argument("--gpus", default="0", help="comma-separated GPU ids")
    parser.add_argument("--num-processes", type=int, default=None, help="accelerate processes")
    parser.add_argument("--dry-run", action="store_true", help="print commands without running")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="OmniVoice data preparation and training")
    sub = parser.add_subparsers(dest="command", required=True)

    prepare = sub.add_parser("prepare", help="validate JSONL and extract audio tokens")
    prepare.add_argument("--input", required=True, help="input JSONL manifest")
    prepare.add_argument("--output-dir", required=True, help="token output directory")
    prepare.add_argument("--dev-jsonl", default=None, help="optional separate dev manifest")
    prepare.add_argument("--dev-ratio", type=float, default=0.05, help="dev split ratio")
    prepare.add_argument("--seed", type=int, default=42, help="split shuffle seed")
    prepare.add_argument("--tokenizer", default=DEFAULT_TOKENIZER, help="audio tokenizer path")
    prepare.add_argument("--nj-per-gpu", type=int, default=3, help="tokenizer workers per GPU")
    prepare.add_argument("--gpus", default=None, help="comma-separated GPU ids for tokenization")
    prepare.add_argument("--samples-per-shard", type=int, default=1000)
    prepare.add_argument("--min-length", default="0.0", help="drop audio shorter than this")
    prepare.add_argument("--max-length", default="inf", help="drop audio longer than this")
    prepare.add_argument("--language-id", default=None, help="optional data-config language id")
    prepare.add_argument("--skip-errors", action="store_true", help="continue on bad audio")
    prepare.add_argument("--strict-audio", action="store_true", help="error on missing audio")
    prepare.add_argument("--dry-run", action="store_true", help="print commands without running")

    lora = sub.add_parser("lora", help="LoRA fine-tuning")
    add_common_train_args(lora)
    lora.add_argument("--lora-r", type=int, default=16)
    lora.add_argument("--lora-alpha", type=int, default=32)
    lora.add_argument("--lora-dropout", type=float, default=0.05)

    full = sub.add_parser("full", help="full fine-tuning")
    add_common_train_args(full)

    sub.add_parser("check", help="report GPU and dependency availability")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "prepare":
        return run_prepare(args)
    if args.command == "check":
        return run_check(args)

    use_lora = args.command == "lora"
    if args.learning_rate is None:
        args.learning_rate = 1e-4 if use_lora else 1e-5
    return run_training(args, use_lora)


if __name__ == "__main__":
    raise SystemExit(main())
