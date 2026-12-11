#!/usr/bin/env python3
"""Standalone evaluation helper for OmniVoice generated speech.

This script is intentionally separate from the Gradio app: evaluation needs
extra models and, for SIM-o / UTMOS, a CUDA GPU. It supports three modes.

Lightweight mode (default, no GPU or eval models required)
    python evaluate.py --manifest examples/eval_manifest.jsonl --wav-dir outputs

Official mode (requires `pip install "omnivoice[eval]"`, CUDA and the released
evaluation models from https://huggingface.co/k2-fsa/TTS_eval_models)
    python evaluate.py --official-test-set seedtts_en \
        --wav-dir results/seedtts_en \
        --test-list download/tts_eval_datasets/seedtts_test_en.jsonl \
        --eval-model-dir download/tts_eval_models \
        --out-dir eval_report --run

Demo mode (synthetic audio, no extra dependencies)
    python evaluate.py --demo

Lightweight manifest fields (one JSON object per line):
    id         required  sample id; also the WAV stem when `wav` is omitted
    text       required  reference transcript
    wav        optional  path to generated audio (default: <wav-dir>/<id>.wav)
    asr_text   optional  hypothesis transcript; if absent and --asr-model is
                         given, the WAV is transcribed with Whisper
    ref_audio  optional  reference speaker clip (used by official SIM-o)
    language   optional  language name or code

Metrics
    WER / CER   computed locally from `asr_text` or a Whisper transcript
    Audio stats duration, RMS, peak, clipping and silence ratios
    SIM-o       official evaluation model (official mode only)
    UTMOS       official evaluation model (official mode only)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

# --------------------------------------------------------------------------- #
# Text normalization and error rate
# --------------------------------------------------------------------------- #
_PUNCT_RE = re.compile(r"[^\w\s\u4e00-\u9fff]", re.UNICODE)
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_SPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    text = (text or "").lower()
    text = _PUNCT_RE.sub(" ", text)
    text = _SPACE_RE.sub(" ", text).strip()
    return text


def tokenize(text: str, metric: str) -> list[str]:
    text = normalize_text(text)
    if metric == "cer":
        return [char for char in text if not char.isspace()]
    return text.split()


def choose_metric(text: str, requested: str) -> str:
    """Use CER automatically for CJK text, WER otherwise."""
    if requested in ("wer", "cer"):
        return requested
    return "cer" if _CJK_RE.search(text or "") else "wer"


def edit_distance(ref: list[str], hyp: list[str]) -> tuple[int, int, int, int]:
    """Return (distance, substitutions, deletions, insertions)."""
    n, m = len(ref), len(hyp)
    prev = [(j, 0, 0, j) for j in range(m + 1)]
    for i in range(1, n + 1):
        cur = [(i, 0, i, 0)]
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                cur.append(prev[j - 1])
            else:
                sub = prev[j - 1]
                dele = prev[j]
                ins = cur[j - 1]
                candidates = [
                    (sub[0] + 1, sub[1] + 1, sub[2], sub[3]),
                    (dele[0] + 1, dele[1], dele[2] + 1, dele[3]),
                    (ins[0] + 1, ins[1], ins[2], ins[3] + 1),
                ]
                cur.append(min(candidates, key=lambda value: value[0]))
        prev = cur
    return prev[m]


def compute_errors(ref_text: str, hyp_text: str, metric: str) -> dict:
    ref = tokenize(ref_text, metric)
    hyp = tokenize(hyp_text, metric)
    distance, subs, dels, ins = edit_distance(ref, hyp)
    return {
        "metric": metric.upper(),
        "reference_units": len(ref),
        "hypothesis_units": len(hyp),
        "errors": distance,
        "substitutions": subs,
        "deletions": dels,
        "insertions": ins,
        "rate": distance / max(len(ref), 1),
    }


# --------------------------------------------------------------------------- #
# Audio statistics
# --------------------------------------------------------------------------- #
def audio_stats(path: str) -> dict:
    import numpy as np
    import soundfile as sf

    data, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    mono = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
    duration = len(mono) / sample_rate if sample_rate else 0.0

    if len(mono) == 0:
        return {
            "sample_rate": int(sample_rate),
            "channels": int(data.shape[1]),
            "duration_sec": 0.0,
            "rms_dbfs": -120.0,
            "peak_dbfs": -120.0,
            "clipping_ratio": 0.0,
            "silence_ratio": 1.0,
        }

    rms = float(np.sqrt(np.mean(np.square(mono))))
    peak = float(np.max(np.abs(mono)))

    def _db(value: float) -> float:
        return 20.0 * math.log10(max(value, 1e-12))

    return {
        "sample_rate": int(sample_rate),
        "channels": int(data.shape[1]),
        "duration_sec": round(float(duration), 3),
        "rms_dbfs": round(_db(rms), 2),
        "peak_dbfs": round(_db(peak), 2),
        "clipping_ratio": round(float(np.mean(np.abs(mono) >= 0.999)), 4),
        "silence_ratio": round(float(np.mean(np.abs(mono) < 1e-3)), 4),
    }


# --------------------------------------------------------------------------- #
# Optional Whisper transcription
# --------------------------------------------------------------------------- #
def transcribe(path: str, model_name: str | None, device: str | None):
    """Return (text, backend) or (None, reason)."""
    if not model_name:
        return None, "no --asr-model given"

    try:
        from faster_whisper import WhisperModel

        model = WhisperModel(model_name, device=device or "auto", compute_type="int8")
        segments, _info = model.transcribe(path, beam_size=1)
        text = " ".join(segment.text.strip() for segment in segments).strip()
        return text, "faster-whisper"
    except Exception as first_error:  # noqa: BLE001
        pass

    try:
        from transformers import pipeline

        use_cpu = device in (None, "", "cpu", "auto")
        asr = pipeline(
            "automatic-speech-recognition",
            model=model_name,
            device=-1 if use_cpu else 0,
        )
        output = asr(path)
        text = output.get("text") if isinstance(output, dict) else str(output)
        return (text or "").strip(), "transformers"
    except Exception as second_error:  # noqa: BLE001
        return None, f"no ASR backend ({first_error}; {second_error})"


# --------------------------------------------------------------------------- #
# Manifest handling
# --------------------------------------------------------------------------- #
def load_manifest(path: str, wav_dir: str | None) -> list[dict]:
    items = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{line_no}: invalid JSON ({exc})") from exc

            item_id = str(row.get("id") or f"sample_{line_no:04d}")
            wav = row.get("wav") or row.get("audio")
            if not wav:
                wav = os.path.join(wav_dir or "", f"{item_id}.wav")
            items.append(
                {
                    "id": item_id,
                    "text": row.get("text", ""),
                    "wav": wav,
                    "asr_text": row.get("asr_text") or row.get("hypothesis"),
                    "ref_audio": row.get("ref_audio"),
                    "language": row.get("language") or row.get("language_id"),
                }
            )
    return items


def evaluate_manifest(items, metric, asr_model, device, logger=print) -> list[dict]:
    results = []
    for item in items:
        record = {"id": item["id"], "wav": item["wav"]}
        wav_exists = os.path.exists(item["wav"])
        record["wav_exists"] = wav_exists

        if wav_exists:
            try:
                record["audio"] = audio_stats(item["wav"])
            except Exception as exc:  # noqa: BLE001
                record["audio_error"] = str(exc)
        else:
            record["audio_error"] = "file not found"

        hyp = item.get("asr_text")
        backend = "manifest"
        if not hyp and wav_exists:
            hyp, backend = transcribe(item["wav"], asr_model, device)
        record["asr_backend"] = backend

        if hyp is not None:
            chosen = choose_metric(item.get("text", ""), metric)
            record["error"] = compute_errors(item.get("text", ""), hyp, chosen)
        else:
            record["error"] = None

        results.append(record)
        status = "ok" if record["error"] else "no transcript"
        logger(f"[{item['id']}] {status}")
    return results


def summarize(results: list[dict]) -> dict:
    errors = [record["error"] for record in results if record.get("error")]
    audio = [record["audio"] for record in results if record.get("audio")]

    summary = {
        "samples": len(results),
        "evaluated": len(errors),
        "missing_wav": sum(1 for record in results if not record.get("wav_exists")),
    }
    if errors:
        total_errors = sum(entry["errors"] for entry in errors)
        total_units = sum(entry["reference_units"] for entry in errors)
        summary.update(
            {
                "metric": errors[0]["metric"],
                "mean_error_rate": sum(entry["rate"] for entry in errors) / len(errors),
                "corpus_error_rate": total_errors / max(total_units, 1),
                "total_errors": total_errors,
                "total_units": total_units,
            }
        )
    if audio:
        summary.update(
            {
                "mean_duration_sec": sum(entry["duration_sec"] for entry in audio) / len(audio),
                "mean_rms_dbfs": sum(entry["rms_dbfs"] for entry in audio) / len(audio),
                "max_clipping_ratio": max(entry["clipping_ratio"] for entry in audio),
            }
        )
    return summary


# --------------------------------------------------------------------------- #
# Report writing
# --------------------------------------------------------------------------- #
def write_report(results, summary, out_dir, meta) -> tuple[Path, Path]:
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)

    payload = {"meta": meta, "summary": summary, "results": results}
    json_path = output / "report.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = ["# OmniVoice evaluation report", ""]
    lines.append(f"- Mode: **{meta.get('mode', 'lightweight')}**")
    if meta.get("manifest"):
        lines.append(f"- Manifest: `{meta['manifest']}`")
    if meta.get("test_set"):
        lines.append(f"- Test set: `{meta['test_set']}`")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---|")
    lines.append(f"| Samples | {summary['samples']} |")
    lines.append(f"| Evaluated | {summary['evaluated']} |")
    lines.append(f"| Missing WAV | {summary['missing_wav']} |")
    if "mean_error_rate" in summary:
        lines.append(f"| {summary['metric']} (mean) | {summary['mean_error_rate']:.4f} |")
        lines.append(
            f"| {summary['metric']} (corpus) | {summary['corpus_error_rate']:.4f} |"
        )
    if "mean_duration_sec" in summary:
        lines.append(f"| Mean duration | {summary['mean_duration_sec']:.2f}s |")
        lines.append(f"| Mean RMS | {summary['mean_rms_dbfs']:.2f} dBFS |")
        lines.append(f"| Max clipping | {summary['max_clipping_ratio']:.2%} |")
    lines.append("")
    lines.append("## Per-sample results")
    lines.append("")
    lines.append("| ID | WAV | Duration | WER/CER | Transcript |")
    lines.append("|---|---|---|---|---|")
    for record in results:
        wav_name = os.path.basename(record["wav"])
        duration = record.get("audio", {}).get("duration_sec")
        duration_text = f"{duration:.2f}s" if duration is not None else "-"
        error = record.get("error")
        error_text = f"{error['rate']:.4f} {error['metric']}" if error else "-"
        transcript = record.get("asr_backend", "-")
        lines.append(f"| {record['id']} | {wav_name} | {duration_text} | {error_text} | {transcript} |")

    markdown_path = output / "report.md"
    markdown_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, markdown_path


# --------------------------------------------------------------------------- #
# Official evaluation mode
# --------------------------------------------------------------------------- #
OFFICIAL_TEST_SETS = {
    "librispeech_pc": {"wer": "hubert", "sim": True, "mos": True},
    "seedtts_en": {"wer": "seedtts", "sim": True, "mos": True, "lang": "en"},
    "seedtts_zh": {"wer": "seedtts", "sim": True, "mos": True, "lang": "zh"},
    "minimax": {"wer": "minimax", "sim": True, "mos": False},
    "fleurs": {"wer": "fleurs", "sim": True, "mos": False},
}


def official_commands(test_set, wav_dir, test_list, model_dir, out_dir) -> list[list[str]]:
    if test_set not in OFFICIAL_TEST_SETS:
        raise SystemExit(
            f"Unknown test set '{test_set}'. Choose from: {', '.join(OFFICIAL_TEST_SETS)}"
        )
    spec = OFFICIAL_TEST_SETS[test_set]
    os.makedirs(out_dir, exist_ok=True)
    python = sys.executable
    commands = []

    if spec["sim"]:
        commands.append(
            [
                python, "-m", "omnivoice.eval.speaker_similarity.sim",
                "--wav-path", wav_dir,
                "--test-list", test_list,
                "--decode-path", os.path.join(out_dir, f"{test_set}.sim.log"),
                "--model-dir", model_dir,
            ]
        )

    wer_log = os.path.join(out_dir, f"{test_set}.wer.log")
    if test_set == "fleurs":
        commands.append(
            [
                python, "omnivoice/eval/wer/fleurs.py",
                "--wav-path", wav_dir,
                "--test-list", test_list,
                "--decode-path", wer_log,
                "--model-card", "omniASR_LLM_Unlimited_7B_v2",
                "--chunk-size", "100",
                "--batch-size", "50",
            ]
        )
    else:
        command = [
            python, "-m", f"omnivoice.eval.wer.{spec['wer']}",
            "--wav-path", wav_dir,
            "--test-list", test_list,
            "--decode-path", wer_log,
            "--model-dir", model_dir,
        ]
        if spec.get("lang"):
            command.extend(["--lang", spec["lang"]])
        commands.append(command)

    if spec["mos"]:
        commands.append(
            [
                python, "-m", "omnivoice.eval.mos.utmos",
                "--wav-path", wav_dir,
                "--test-list", test_list,
                "--decode-path", os.path.join(out_dir, f"{test_set}.mos.log"),
                "--model-dir", model_dir,
            ]
        )
    return commands


def run_official(args) -> int:
    commands = official_commands(
        args.official_test_set,
        args.wav_dir,
        args.test_list,
        args.eval_model_dir,
        args.out_dir,
    )
    print("Official evaluation commands:\n")
    for command in commands:
        print("  " + " ".join(command))
    if not args.run:
        print("\nDry run. Add --run to execute.")
        return 0

    for command in commands:
        print("\n$ " + " ".join(command))
        completed = subprocess.run(command, check=False)
        if completed.returncode != 0:
            print(f"Command failed with exit code {completed.returncode}.")
            return completed.returncode
    print(f"\nLogs written to {args.out_dir}")
    return 0


# --------------------------------------------------------------------------- #
# Demo mode
# --------------------------------------------------------------------------- #
def run_demo() -> int:
    try:
        import numpy as np
        import soundfile as sf
    except Exception as exc:  # noqa: BLE001
        print(f"Demo needs numpy and soundfile: {exc}")
        return 1

    workdir = tempfile.mkdtemp(prefix="omnivoice_eval_demo_")
    sample_rate = 16000
    timeline = np.linspace(0.0, 1.0, sample_rate, endpoint=False)
    for index, frequency in enumerate([220.0, 330.0], start=1):
        wave = 0.2 * np.sin(2.0 * math.pi * frequency * timeline)
        sf.write(os.path.join(workdir, f"sample_{index:02d}.wav"), wave, sample_rate)

    manifest = os.path.join(workdir, "manifest.jsonl")
    rows = [
        {"id": "sample_01", "text": "hello world", "asr_text": "hello word"},
        {"id": "sample_02", "text": "the quick brown fox", "asr_text": "the quick brown fox"},
    ]
    with open(manifest, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

    items = load_manifest(manifest, workdir)
    results = evaluate_manifest(items, "auto", None, "cpu")
    summary = summarize(results)
    json_path, markdown_path = write_report(
        results, summary, os.path.join(workdir, "report"),
        {"mode": "demo", "manifest": manifest},
    )
    print("\nDemo summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    print(f"\nReport: {markdown_path}")
    print(f"JSON:   {json_path}")
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="OmniVoice evaluation helper")
    parser.add_argument("--manifest", help="JSONL manifest for lightweight mode")
    parser.add_argument("--wav-dir", default=".", help="directory containing generated WAVs")
    parser.add_argument("--out-dir", default="eval_report", help="report output directory")
    parser.add_argument(
        "--metric", choices=["auto", "wer", "cer"], default="auto",
        help="error metric; auto uses CER for CJK text",
    )
    parser.add_argument("--asr-model", default=None, help="Whisper model for WER (optional)")
    parser.add_argument("--device", default="auto", help="ASR device (cpu, cuda:0, auto)")
    parser.add_argument("--demo", action="store_true", help="run a synthetic demo")
    parser.add_argument(
        "--official-test-set", choices=sorted(OFFICIAL_TEST_SETS),
        help="official test set to evaluate",
    )
    parser.add_argument("--test-list", help="official test list JSONL")
    parser.add_argument("--eval-model-dir", help="k2-fsa/TTS_eval_models directory")
    parser.add_argument("--run", action="store_true", help="execute official commands")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    if args.demo:
        return run_demo()

    if args.official_test_set:
        if not (args.test_list and args.eval_model_dir):
            raise SystemExit("--official-test-set needs --test-list and --eval-model-dir")
        return run_official(args)

    if not args.manifest:
        raise SystemExit("Provide --manifest, --official-test-set or --demo")

    items = load_manifest(args.manifest, args.wav_dir)
    if not items:
        raise SystemExit("The manifest is empty.")

    results = evaluate_manifest(items, args.metric, args.asr_model, args.device)
    summary = summarize(results)
    json_path, markdown_path = write_report(
        results, summary, args.out_dir,
        {
            "mode": "lightweight",
            "manifest": args.manifest,
            "wav_dir": args.wav_dir,
            "metric": args.metric,
            "asr_model": args.asr_model,
        },
    )

    print("\nSummary:")
    for key, value in summary.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")
    print(f"\nReport: {markdown_path}")
    print(f"JSON:   {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
