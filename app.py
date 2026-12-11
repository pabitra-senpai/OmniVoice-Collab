#!/usr/bin/env python3
"""
OmniVoice Studio - a Gradio web UI for k2-fsa/OmniVoice.

Features
--------
* Voice cloning from a 3-10s reference clip (optional transcript)
* Voice design from text attributes (gender, age, pitch, accent, ...)
* Auto voice (let the model pick a voice)
* Generation params: num_step, speed, duration, seed, text normalization
* Batch inference from a JSONL file -> zip download
* Optional "save a copy" to Google Drive / any directory
* Public share link (--share) for full remote access

Run locally:
    python app.py
Run on Colab:
    python app.py --share --port 7860
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import tempfile
import time
import traceback
import zipfile
from datetime import datetime
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np

import gradio as gr

try:
    import soundfile as sf
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Please install soundfile:  pip install soundfile") from exc

MODEL_ID = os.environ.get("OMNIVOICE_MODEL", "k2-fsa/OmniVoice")
SAMPLE_RATE = 24000

_model = None

MODE_KEYS = {
    "Voice Cloning": "clone",
    "Voice Design": "design",
    "Auto Voice": "auto",
}


# --------------------------------------------------------------------------- #
# Model handling
# --------------------------------------------------------------------------- #
def _pick_device():
    """Return (device_map, dtype) for the current machine."""
    import torch

    if torch.cuda.is_available():
        return "cuda:0", torch.float16
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.float32


def get_model(force_reload: bool = False):
    """Lazily load (and optionally reload) the OmniVoice model."""
    global _model
    if _model is not None and not force_reload:
        return _model

    if force_reload:
        _model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    import torch
    from omnivoice import OmniVoice

    device, dtype = _pick_device()
    print(f"[OmniVoice] loading {MODEL_ID} on {device} ({dtype}) ...", flush=True)
    try:
        _model = OmniVoice.from_pretrained(MODEL_ID, device_map=device, dtype=dtype)
    except TypeError:
        # Older/newer versions may not accept `dtype`.
        _model = OmniVoice.from_pretrained(MODEL_ID, device_map=device)
    print("[OmniVoice] model ready", flush=True)
    return _model


def system_info() -> str:
    import torch

    lines = [
        f"Python : {sys.version.split()[0]}",
        f"PyTorch: {torch.__version__}",
    ]
    try:
        import omnivoice

        lines.append(f"OmniVoice: {getattr(omnivoice, '__version__', 'unknown')}")
    except Exception:
        pass
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        lines.append(f"GPU    : {torch.cuda.get_device_name(0)}")
        lines.append(f"VRAM   : {props.total_memory / 1e9:.1f} GB")
    else:
        lines.append("GPU    : none (running on CPU, will be slow)")
    lines.append(f"Model  : {MODEL_ID}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Core generation
# --------------------------------------------------------------------------- #
def _to_wav(audio) -> np.ndarray:
    """Normalise whatever OmniVoice returns into a 1-D float32 waveform."""
    if isinstance(audio, (list, tuple)):
        wav = audio[0]
    else:
        wav = audio
    wav = np.asarray(wav, dtype=np.float32).squeeze()
    if wav.ndim > 1:
        wav = wav.reshape(-1)
    return np.clip(wav, -1.0, 1.0)


def generate_wav(
    text: str,
    ref_audio: str | None = None,
    ref_text: str | None = None,
    instruct: str | None = None,
    num_step: int = 32,
    speed: float | None = None,
    duration: float | None = None,
    normalize_text: bool = False,
    seed: int | None = None,
):
    """Run one generation. Returns (waveform, elapsed_seconds)."""
    if not text or not text.strip():
        raise ValueError("Empty text.")

    model = get_model()
    kwargs: dict = {"text": text.strip()}

    if num_step:
        kwargs["num_step"] = int(num_step)
    if normalize_text:
        kwargs["normalize_text"] = True
    if speed is not None and float(speed) > 0:
        kwargs["speed"] = float(speed)
    if duration is not None and float(duration) > 0:
        kwargs["duration"] = float(duration)

    if seed is not None and int(seed) >= 0:
        try:
            import torch

            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))
        except Exception:
            pass
        np.random.seed(int(seed))

    if ref_audio:
        kwargs["ref_audio"] = ref_audio
        if ref_text and ref_text.strip():
            kwargs["ref_text"] = ref_text.strip()
    if instruct and instruct.strip():
        kwargs["instruct"] = instruct.strip()

    t0 = time.time()
    audio = model.generate(**kwargs)
    elapsed = time.time() - t0
    return _to_wav(audio), elapsed


def _write_wav(wav: np.ndarray, path: str) -> str:
    sf.write(path, wav, SAMPLE_RATE)
    return path


def _save_copy(src: str, out_dir: str, prefix: str = "omnivoice") -> str | None:
    """Copy a generated wav to a user directory (e.g. Google Drive)."""
    out_dir = (out_dir or "").strip()
    if not out_dir:
        return None
    target = Path(out_dir).expanduser()
    target.mkdir(parents=True, exist_ok=True)
    dest = target / f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}.wav"
    shutil.copy2(src, dest)
    return str(dest)


# --------------------------------------------------------------------------- #
# UI callbacks
# --------------------------------------------------------------------------- #
def ui_generate(
    text,
    mode,
    ref_audio,
    ref_text,
    instruct,
    num_step,
    speed,
    duration,
    normalize_text,
    seed,
    save_copy,
    out_dir,
):
    mode_key = MODE_KEYS.get(mode, "auto")

    if mode_key == "clone" and not ref_audio:
        raise gr.Error("Voice Cloning requires a reference audio clip (3-10 seconds).")
    if mode_key == "design" and not (instruct and instruct.strip()):
        raise gr.Error("Voice Design requires an instruction, e.g. female, low pitch, british accent")

    try:
        wav, elapsed = generate_wav(
            text=text,
            ref_audio=ref_audio if mode_key == "clone" else None,
            ref_text=ref_text if mode_key == "clone" else None,
            instruct=instruct if mode_key == "design" else None,
            num_step=int(num_step or 32),
            speed=float(speed) if speed else None,
            duration=float(duration) if duration else None,
            normalize_text=bool(normalize_text),
            seed=int(seed) if seed is not None else -1,
        )
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        raise gr.Error(f"Generation failed: {exc}") from exc

    fd, out_path = tempfile.mkstemp(prefix="omnivoice_", suffix=".wav")
    os.close(fd)
    _write_wav(wav, out_path)

    audio_sec = len(wav) / SAMPLE_RATE
    rtf = elapsed / audio_sec if audio_sec > 0 else 0.0
    lines = [
        "✅ Generation completed",
        f"⏱️ Generation time : {elapsed:.2f}s",
        f"🔊 Audio length     : {audio_sec:.2f}s",
        f"⚡ RTF              : {rtf:.3f}",
    ]

    if save_copy:
        saved = _save_copy(out_path, out_dir, prefix=mode_key)
        if saved:
            lines.append(f"💾 Saved to         : {saved}")

    return out_path, out_path, "\n".join(lines)


def ui_batch(jsonl_path, num_step, speed, normalize_text, save_copy, out_dir):
    if not jsonl_path:
        raise gr.Error("Please upload a .jsonl file.")

    path = jsonl_path if isinstance(jsonl_path, str) else getattr(jsonl_path, "name", None)
    if not path or not os.path.exists(path):
        raise gr.Error("Could not read the uploaded file.")

    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise gr.Error(f"Line {line_no}: invalid JSON ({exc})") from exc

    if not rows:
        raise gr.Error("The JSONL file is empty.")

    workdir = Path(tempfile.mkdtemp(prefix="omnivoice_batch_"))
    log = []

    for idx, item in enumerate(rows):
        item_id = str(item.get("id", f"sample_{idx:04d}")).replace("/", "_").replace("\\", "_")
        text = (item.get("text") or "").strip()
        if not text:
            log.append(f"[{idx}] {item_id}: skipped (no text)")
            continue
        try:
            wav, elapsed = generate_wav(
                text=text,
                ref_audio=item.get("ref_audio"),
                ref_text=item.get("ref_text"),
                instruct=item.get("instruct"),
                num_step=int(item.get("num_step", num_step) or num_step),
                speed=item.get("speed", speed),
                duration=item.get("duration"),
                normalize_text=bool(item.get("normalize_text", normalize_text)),
                seed=item.get("seed"),
            )
            out_path = str(workdir / f"{item_id}.wav")
            _write_wav(wav, out_path)
            if save_copy:
                _save_copy(out_path, out_dir, prefix=f"batch_{item_id}")
            log.append(f"[{idx}] {item_id}: ok ({len(wav) / SAMPLE_RATE:.2f}s, {elapsed:.1f}s)")
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            log.append(f"[{idx}] {item_id}: FAILED - {exc}")

    zip_path = workdir.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for wav_file in sorted(workdir.glob("*.wav")):
            zf.write(wav_file, arcname=wav_file.name)

    log.append(f"\n📦 {len(list(workdir.glob('*.wav')))} file(s) zipped.")
    return str(zip_path), "\n".join(log)


def ui_reload():
    try:
        get_model(force_reload=True)
        return "✅ Model reloaded.\n\n" + system_info()
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        return f"❌ Reload failed: {exc}"


def ui_mode(mode):
    return (
        gr.update(visible=mode == "Voice Cloning"),
        gr.update(visible=mode == "Voice Design"),
        gr.update(visible=mode == "Auto Voice"),
    )


# --------------------------------------------------------------------------- #
# Build UI
# --------------------------------------------------------------------------- #
def build_demo() -> gr.Blocks:
    with gr.Blocks(title="OmniVoice Studio", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
# 🎙️ OmniVoice Studio
**Voice cloning / voice design / auto voice TTS in 600+ languages**

> The first time you click Generate, the model will be downloaded and loaded (this can take a few minutes).
"""
        )

        with gr.Tabs():
            # ---------------------------- Single ---------------------------- #
            with gr.Tab("🎧 Single generation"):
                with gr.Row():
                    with gr.Column(scale=3):
                        mode = gr.Radio(
                            list(MODE_KEYS.keys()),
                            value="Voice Cloning",
                            label="Mode",
                        )
                        text = gr.Textbox(
                            label="Text to speak",
                            lines=5,
                            placeholder="Type the sentence you want the model to speak...",
                        )

                        with gr.Group(visible=True) as clone_group:
                            ref_audio = gr.Audio(
                                label="Reference audio (3-10 seconds)",
                                type="filepath",
                                sources=["upload", "microphone"],
                            )
                            ref_text = gr.Textbox(
                                label="Reference transcript (optional)",
                                placeholder="Leave blank and Whisper will transcribe it automatically",
                            )

                        with gr.Group(visible=False) as design_group:
                            instruct = gr.Textbox(
                                label="Voice instruction",
                                value="female, low pitch, british accent",
                                placeholder="e.g. male, elderly, whisper  |  female, child, american accent",
                            )

                        with gr.Group(visible=False) as auto_group:
                            gr.Markdown(
                                "_With no reference audio or instruction, the model will pick a voice automatically._"
                            )

                        with gr.Accordion("⚙️ Generation parameters", open=False):
                            num_step = gr.Slider(
                                minimum=8, maximum=64, value=32, step=1,
                                label="num_step (lower = faster, higher = better quality)",
                            )
                            speed = gr.Slider(
                                minimum=0.5, maximum=2.0, value=1.0, step=0.05,
                                label="speed (>1 = faster speech)",
                            )
                            duration = gr.Number(
                                value=0, label="duration (seconds, 0 = auto; overrides speed)"
                            )
                            normalize_text = gr.Checkbox(
                                value=False,
                                label="Normalize numbers / text (requires omnivoice[tn])",
                            )
                            seed = gr.Number(value=-1, label="seed (-1 = random)")

                        with gr.Accordion("💾 Save a copy (Drive / local)", open=False):
                            save_copy = gr.Checkbox(
                                value=False, label="Save a copy of each output"
                            )
                            out_dir = gr.Textbox(
                                value="/content/drive/MyDrive/OmniVoice_Outputs",
                                label="Save directory",
                            )

                        generate_btn = gr.Button("🚀 Generate", variant="primary")

                    with gr.Column(scale=2):
                        out_audio = gr.Audio(
                            label="Generated audio", type="filepath", interactive=False
                        )
                        out_file = gr.File(label="⬇️ Download WAV")
                        status = gr.Textbox(label="Status", lines=6, interactive=False)

                mode.change(
                    ui_mode,
                    inputs=mode,
                    outputs=[clone_group, design_group, auto_group],
                )

                generate_btn.click(
                    ui_generate,
                    inputs=[
                        text, mode, ref_audio, ref_text, instruct,
                        num_step, speed, duration, normalize_text, seed,
                        save_copy, out_dir,
                    ],
                    outputs=[out_audio, out_file, status],
                )

            # ---------------------------- Batch ----------------------------- #
            with gr.Tab("📦 Batch (JSONL)"):
                gr.Markdown(
                    """
Each line is a JSON object. Only `id` and `text` are required; everything else is optional.

```json
{"id": "sample_001", "text": "Hello world"}
{"id": "sample_002", "text": "This is a cloned voice.", "ref_audio": "/content/drive/MyDrive/ref.wav", "ref_text": "..."}
{"id": "sample_003", "text": "This is a test.", "instruct": "male, british accent"}
```

Fields: `id`, `text`, `ref_audio`, `ref_text`, `instruct`, `num_step`, `speed`, `duration`, `seed`, `normalize_text`
"""
                )
                with gr.Row():
                    with gr.Column(scale=3):
                        batch_file = gr.File(
                            label="Upload .jsonl",
                            file_types=[".jsonl", ".json", ".txt"],
                            file_count="single",
                            type="filepath",
                        )
                        batch_num_step = gr.Slider(
                            minimum=8, maximum=64, value=32, step=1, label="Default num_step"
                        )
                        batch_speed = gr.Slider(
                            minimum=0.5, maximum=2.0, value=1.0, step=0.05,
                            label="Default speed",
                        )
                        batch_norm = gr.Checkbox(value=False, label="Normalize text")
                        batch_save = gr.Checkbox(value=False, label="Save copies to directory")
                        batch_out_dir = gr.Textbox(
                            value="/content/drive/MyDrive/OmniVoice_Outputs",
                            label="Save directory",
                        )
                        batch_btn = gr.Button("▶️ Run batch", variant="primary")
                    with gr.Column(scale=2):
                        batch_zip = gr.File(label="⬇️ Results (.zip)")
                        batch_log = gr.Textbox(
                            label="Log", lines=16, interactive=False
                        )

                batch_btn.click(
                    ui_batch,
                    inputs=[batch_file, batch_num_step, batch_speed, batch_norm, batch_save, batch_out_dir],
                    outputs=[batch_zip, batch_log],
                )

            # ---------------------------- System ---------------------------- #
            with gr.Tab("🛠️ System"):
                info = gr.Textbox(label="Environment", lines=8, interactive=False)
                reload_btn = gr.Button("🔄 Reload model")
                reload_btn.click(ui_reload, outputs=info)
                gr.Markdown(
                    """
**Tips**
- Use a 3-10 second reference audio clip for the best results.
- In cross-lingual cloning, the accent comes from the reference audio language.
- If you hit OOM, lower `num_step` or restart the runtime.
- Without `--share` you only get a local URL.
"""
                )

        demo.load(system_info, outputs=info)

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="OmniVoice Gradio Studio")
    parser.add_argument("--host", default="0.0.0.0", help="server bind address")
    parser.add_argument("--port", type=int, default=7860, help="server port")
    parser.add_argument("--share", action="store_true", help="create a public gradio.live link")
    parser.add_argument("--preload", action="store_true", help="load the model before launching")
    parser.add_argument("--model", default=None, help="override model id")
    args = parser.parse_args()

    global MODEL_ID
    if args.model:
        MODEL_ID = args.model

    if args.preload:
        try:
            get_model()
        except Exception:  # noqa: BLE001
            traceback.print_exc()

    demo = build_demo()
    demo.queue(max_size=16).launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        show_error=True,
        debug=False,
    )


if __name__ == "__main__":
    main()
