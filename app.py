#!/usr/bin/env python3
"""
OmniVoice Studio - a Gradio web UI for k2-fsa/OmniVoice.

Exposes the full inference surface of OmniVoice:
* Voice cloning (reference audio or a reusable .pt voice prompt)
* Voice design (gender / age / pitch / accent ...)
* Auto voice
* All generation parameters (num_step, guidance_scale, t_shift, denoise,
  temperatures, post/pre-processing, long-form chunking, duration, speed...)
* Language selection
* LoRA adapters
* FlashInfer acceleration (+ optional CUDA graphs)
* Whisper ASR model/device selection
* Batch inference from JSONL
* Optional "save a copy" to Google Drive / any directory
* Public share link (--share) for remote access

Run locally:
    python app.py
Run on Colab:
    python app.py --share --port 7860
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import re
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
DEFAULT_SAMPLE_RATE = 24000

_model = None
_model_device: str | None = None
_model_dtype: str | None = None
_device_pref = os.environ.get("OMNIVOICE_DEVICE", "auto")
_dtype_pref = os.environ.get("OMNIVOICE_DTYPE", "auto")
_asr_model_name: str | None = os.environ.get("OMNIVOICE_ASR_MODEL") or None
_asr_device: str | None = os.environ.get("OMNIVOICE_ASR_DEVICE") or None
LAST_SKIPPED: list[str] = []

MODE_KEYS = {
    "Voice Cloning": "clone",
    "Voice Design": "design",
    "Auto Voice": "auto",
}

DESIGN_GENDERS = ["male", "female"]
DESIGN_AGES = ["child", "teenager", "young adult", "middle-aged", "elderly"]
DESIGN_PITCHES = [
    "very low pitch",
    "low pitch",
    "moderate pitch",
    "high pitch",
    "very high pitch",
]
DESIGN_STYLES = ["whisper"]
DESIGN_ACCENTS = [
    "american accent",
    "british accent",
    "australian accent",
    "canadian accent",
    "indian accent",
    "chinese accent",
    "korean accent",
    "japanese accent",
    "portuguese accent",
    "russian accent",
]
DESIGN_DIALECTS = [
    "河南话",
    "陕西话",
    "四川话",
    "贵州话",
    "云南话",
    "桂林话",
    "济南话",
    "石家庄话",
    "甘肃话",
    "宁夏话",
    "青岛话",
    "东北话",
]
# English translations are display-only. The Chinese value is what OmniVoice
# expects, so it is still sent to the model unchanged.
DESIGN_DIALECT_EN = {
    "河南话": "Henan dialect",
    "陕西话": "Shaanxi dialect",
    "四川话": "Sichuan dialect",
    "贵州话": "Guizhou dialect",
    "云南话": "Yunnan dialect",
    "桂林话": "Guilin dialect",
    "济南话": "Jinan dialect",
    "石家庄话": "Shijiazhuang dialect",
    "甘肃话": "Gansu dialect",
    "宁夏话": "Ningxia dialect",
    "青岛话": "Qingdao dialect",
    "东北话": "Northeastern Mandarin",
}
DIALECT_CHOICES = ["Any"] + [
    (f"{name} ({DESIGN_DIALECT_EN[name]})", name) for name in DESIGN_DIALECTS
]

LANG_MAP_URL = (
    "https://raw.githubusercontent.com/k2-fsa/OmniVoice/master/docs/lang_id_name_map.tsv"
)
FALLBACK_LANGUAGES = [
    "Arabic", "Bengali", "Burmese", "Catalan", "Chinese", "Czech", "Danish",
    "Dutch", "English", "Filipino", "Finnish", "French", "German", "Greek",
    "Gujarati", "Hebrew", "Hindi", "Hungarian", "Indonesian", "Italian",
    "Japanese", "Khmer", "Korean", "Lao", "Malay", "Marathi", "Nepali",
    "Norwegian", "Persian", "Polish", "Portuguese", "Punjabi", "Romanian",
    "Russian", "Sinhala", "Spanish", "Swahili", "Swedish", "Tamil", "Telugu",
    "Thai", "Turkish", "Ukrainian", "Urdu", "Vietnamese",
]


def _parse_language_tsv(text: str) -> list[str]:
    names = set()
    for line in text.splitlines():
        columns = line.split("\t")
        if len(columns) < 2:
            continue
        language_id, language_name = columns[0].strip(), columns[1].strip()
        if language_name and language_id != "language_id":
            names.add(language_name)
    return sorted(names, key=str.casefold)


def _load_languages() -> list[str]:
    """Load the official OmniVoice language list (600+), with offline fallback."""
    here = Path(__file__).resolve().parent
    candidates = [
        here / "data" / "lang_id_name_map.tsv",
        Path.cwd() / "data" / "lang_id_name_map.tsv",
        Path("/content/data/lang_id_name_map.tsv"),
        Path(tempfile.gettempdir()) / "omnivoice_lang_id_name_map.tsv",
    ]
    for path in candidates:
        try:
            names = _parse_language_tsv(path.read_text(encoding="utf-8"))
        except OSError:
            continue
        if names:
            return names

    try:
        import urllib.request

        with urllib.request.urlopen(LANG_MAP_URL, timeout=5) as response:
            text = response.read().decode("utf-8")
        names = _parse_language_tsv(text)
        if names:
            try:
                cache = Path(tempfile.gettempdir()) / "omnivoice_lang_id_name_map.tsv"
                cache.write_text(text, encoding="utf-8")
            except OSError:
                pass
            return names
    except Exception:
        pass

    return list(FALLBACK_LANGUAGES)


LANGUAGES = _load_languages()

# Official inline non-verbal tags supported by OmniVoice.
NONVERBAL_TAGS = [
    "[laughter]",
    "[sigh]",
    "[confirmation-en]",
    "[question-en]",
    "[question-ah]",
    "[question-oh]",
    "[question-ei]",
    "[question-yi]",
    "[surprise-ah]",
    "[surprise-oh]",
    "[surprise-wa]",
    "[surprise-yo]",
    "[dissatisfaction-hnn]",
]
_NONVERBAL_SET = {tag.strip("[]") for tag in NONVERBAL_TAGS}

OUTPUT_FORMATS = ["wav", "mp3", "flac", "ogg"]
OUTPUT_SAMPLE_RATES = [24000, 16000, 22050, 32000, 44100, 48000]


# --------------------------------------------------------------------------- #
# Model handling
# --------------------------------------------------------------------------- #
def _resolve_device() -> str:
    """Pick the inference device from the user preference (or auto-detect)."""
    import torch

    pref = (_device_pref or "auto").strip().lower()
    if pref in ("", "auto"):
        if torch.cuda.is_available():
            return "cuda:0"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
        return "cpu"

    if pref.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but no CUDA device is available.")
        index = 0
        if ":" in pref:
            try:
                index = int(pref.split(":", 1)[1])
            except ValueError:
                index = 0
        count = torch.cuda.device_count()
        if index >= count:
            raise RuntimeError(
                f"{pref} requested, but only {count} CUDA device(s) are visible."
            )
        return f"cuda:{index}"

    if pref == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            raise RuntimeError("MPS was requested but is not available.")
        return "mps"

    if pref == "xpu":
        xpu = getattr(torch, "xpu", None)
        if xpu is None or not xpu.is_available():
            raise RuntimeError("XPU was requested but is not available.")
        return "xpu"

    return "cpu"


def _resolve_dtype(device: str):
    """Pick the inference dtype from the user preference (or a device default)."""
    import torch

    pref = (_dtype_pref or "auto").strip().lower()
    mapping = {
        "fp16": torch.float16,
        "float16": torch.float16,
        "half": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp32": torch.float32,
        "float32": torch.float32,
        "float": torch.float32,
    }

    if pref in ("", "auto"):
        dtype = torch.float32 if device == "cpu" else torch.float16
    elif pref in mapping:
        dtype = mapping[pref]
    else:
        raise RuntimeError(f"Unknown dtype '{_dtype_pref}'. Use auto/fp16/bf16/fp32.")

    if device == "cpu" and dtype != torch.float32:
        print("[OmniVoice] fp16/bf16 on CPU is unsupported; using fp32.", flush=True)
        dtype = torch.float32

    if device.startswith("cuda") and dtype == torch.bfloat16:
        checker = getattr(torch.cuda, "is_bf16_supported", None)
        if checker is not None and not checker():
            print("[OmniVoice] bf16 is unsupported on this GPU; using fp16.", flush=True)
            dtype = torch.float16

    return dtype


def get_model(force_reload: bool = False):
    """Lazily load (and optionally reload) the OmniVoice model."""
    global _model, _model_device, _model_dtype
    if _model is not None and not force_reload:
        return _model

    if force_reload:
        _model = None
        _model_device = None
        _model_dtype = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    import torch
    from omnivoice import OmniVoice

    device = _resolve_device()
    dtype = _resolve_dtype(device)
    extra = {}
    if _asr_model_name:
        extra["asr_model_name"] = _asr_model_name
    if _asr_device:
        extra["asr_device"] = _asr_device

    print(f"[OmniVoice] loading {MODEL_ID} on {device} ({dtype}) ...", flush=True)
    try:
        _model = OmniVoice.from_pretrained(
            MODEL_ID, device_map=device, dtype=dtype, **extra
        )
    except TypeError:
        try:
            _model = OmniVoice.from_pretrained(MODEL_ID, device_map=device, **extra)
        except TypeError:
            # Very old/new signatures: fall back to the minimal call.
            _model = OmniVoice.from_pretrained(MODEL_ID, device_map=device)
    _model_device = device
    _model_dtype = str(dtype).replace("torch.", "")
    print("[OmniVoice] model ready", flush=True)
    return _model


def _sampling_rate() -> int:
    try:
        sr = getattr(get_model(), "sampling_rate", None)
        return int(sr) if sr else DEFAULT_SAMPLE_RATE
    except Exception:
        return DEFAULT_SAMPLE_RATE


def _load_voice_prompt(path: str):
    from omnivoice import VoiceClonePrompt

    return VoiceClonePrompt.load(path)


def _filter_kwargs(model, kwargs: dict) -> dict:
    """Drop kwargs the installed OmniVoice version does not understand."""
    global LAST_SKIPPED
    LAST_SKIPPED = []
    try:
        params = inspect.signature(model.generate).parameters
    except Exception:
        return kwargs
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    filtered = {}
    for key, value in kwargs.items():
        if key in params:
            filtered[key] = value
        else:
            LAST_SKIPPED.append(key)
    return filtered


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
    if _asr_model_name:
        lines.append(f"ASR    : {_asr_model_name} ({_asr_device or 'auto'})")
    if _model is None:
        lines.append("Status : model not loaded yet")
        lines.append(f"Request: device={_device_pref}, dtype={_dtype_pref}")
    else:
        lines.append(f"Device : {_model_device or _device_pref}")
        lines.append(f"DType  : {_model_dtype or _dtype_pref}")
        lines.append("Status : model loaded")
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
    voice_clone_prompt=None,
    language: str | None = None,
    num_step: int = 32,
    guidance_scale: float = 2.0,
    t_shift: float = 0.1,
    denoise: bool = True,
    position_temperature: float = 5.0,
    class_temperature: float = 0.0,
    layer_penalty_factor: float = 5.0,
    speed: float | None = None,
    duration: float | None = None,
    postprocess_output: bool = True,
    preprocess_prompt: bool = True,
    pad_duration: float = 0.1,
    fade_duration: float = 0.1,
    audio_chunk_duration: float = 15.0,
    audio_chunk_threshold: float = 30.0,
    normalize_text: bool = False,
    seed: int | None = None,
):
    """Run one generation. Returns (waveform, elapsed_seconds)."""
    if not text or not text.strip():
        raise ValueError("Empty text.")

    model = get_model()
    kwargs: dict = {
        "text": text.strip(),
        "num_step": int(num_step) if num_step else 32,
        "guidance_scale": float(guidance_scale),
        "t_shift": float(t_shift),
        "denoise": bool(denoise),
        "position_temperature": float(position_temperature),
        "class_temperature": float(class_temperature),
        "layer_penalty_factor": float(layer_penalty_factor),
        "postprocess_output": bool(postprocess_output),
        "preprocess_prompt": bool(preprocess_prompt),
        "pad_duration": float(pad_duration),
        "fade_duration": float(fade_duration),
        "audio_chunk_duration": float(audio_chunk_duration),
        "audio_chunk_threshold": float(audio_chunk_threshold),
    }

    if normalize_text:
        kwargs["normalize_text"] = True
    if language and str(language).strip():
        kwargs["language"] = str(language).strip()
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

    if voice_clone_prompt is not None:
        kwargs["voice_clone_prompt"] = voice_clone_prompt
    elif ref_audio:
        kwargs["ref_audio"] = ref_audio
        if ref_text and ref_text.strip():
            kwargs["ref_text"] = ref_text.strip()
    if instruct and instruct.strip():
        kwargs["instruct"] = instruct.strip()

    kwargs = _filter_kwargs(model, kwargs)

    t0 = time.time()
    audio = model.generate(**kwargs)
    elapsed = time.time() - t0
    return _to_wav(audio), elapsed


def _write_wav(wav: np.ndarray, path: str, sample_rate: int | None = None) -> str:
    sf.write(path, wav, sample_rate or DEFAULT_SAMPLE_RATE)
    return path


def _safe_filename(name) -> str:
    """Turn a user-supplied prefix into a safe file name stem."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", (name or "").strip()).strip("._")
    return cleaned[:80]


def _resample(wav, src_sr: int, dst_sr: int):
    """Resample audio from src_sr to dst_sr (scipy if available, else numpy)."""
    src_sr, dst_sr = int(src_sr), int(dst_sr)
    if src_sr == dst_sr or len(wav) == 0:
        return wav
    try:
        from math import gcd

        from scipy.signal import resample_poly

        step = gcd(src_sr, dst_sr)
        return np.asarray(
            resample_poly(wav, dst_sr // step, src_sr // step), dtype=np.float32
        )
    except Exception:
        pass

    count = max(1, int(round(len(wav) * dst_sr / src_sr)))
    if count == len(wav):
        return wav
    out = []
    for i in range(count):
        pos = i * (len(wav) - 1) / max(count - 1, 1)
        lo = int(pos)
        hi = min(lo + 1, len(wav) - 1)
        frac = pos - lo
        out.append(float(wav[lo]) * (1.0 - frac) + float(wav[hi]) * frac)
    return np.asarray(out, dtype=np.float32)


def _write_audio(wav, path: str, sample_rate: int, fmt: str) -> str:
    """Write audio in the requested format (WAV / MP3 / FLAC / OGG)."""
    fmt = (fmt or "wav").lower()
    if fmt == "wav":
        sf.write(path, wav, sample_rate, subtype="PCM_16")
    elif fmt == "flac":
        sf.write(path, wav, sample_rate, format="FLAC")
    elif fmt == "ogg":
        sf.write(path, wav, sample_rate, format="OGG", subtype="VORBIS")
    elif fmt == "mp3":
        try:
            sf.write(path, wav, sample_rate, format="MP3")
        except Exception:
            import subprocess

            fd, tmp = tempfile.mkstemp(suffix=".wav")
            os.close(fd)
            try:
                sf.write(tmp, wav, sample_rate, subtype="PCM_16")
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-loglevel", "error", "-i", tmp,
                        "-codec:a", "libmp3lame", "-q:a", "2", path,
                    ],
                    check=True,
                    capture_output=True,
                )
            except FileNotFoundError:
                raise RuntimeError(
                    "MP3 export needs soundfile >= 0.12 with MP3 support, or ffmpeg. "
                    "Install ffmpeg or choose WAV/FLAC/OGG."
                ) from None
            finally:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
    else:
        raise ValueError(f"Unsupported output format: {fmt}")
    return path


def _save_copy(src: str, out_dir: str, prefix: str = "omnivoice") -> str | None:
    """Copy a generated file to a user directory (e.g. Google Drive)."""
    out_dir = (out_dir or "").strip()
    if not out_dir:
        return None
    target = Path(out_dir).expanduser()
    target.mkdir(parents=True, exist_ok=True)
    suffix = Path(src).suffix or ".wav"
    dest = target / f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}{suffix}"
    shutil.copy2(src, dest)
    return str(dest)


# --------------------------------------------------------------------------- #
# UI callbacks
# --------------------------------------------------------------------------- #
def ui_generate(
    text,
    mode,
    language,
    ref_audio,
    ref_text,
    prompt_file,
    instruct,
    num_step,
    speed,
    duration,
    guidance_scale,
    t_shift,
    denoise,
    position_temperature,
    class_temperature,
    layer_penalty_factor,
    postprocess_output,
    preprocess_prompt,
    pad_duration,
    fade_duration,
    audio_chunk_duration,
    audio_chunk_threshold,
    normalize_text,
    seed,
    save_copy,
    out_dir,
    output_format,
    output_sample_rate,
    filename_prefix,
):
    mode_key = MODE_KEYS.get(mode, "auto")
    vc_prompt = None

    if mode_key == "clone":
        if prompt_file:
            try:
                vc_prompt = _load_voice_prompt(prompt_file)
            except Exception as exc:  # noqa: BLE001
                raise gr.Error(f"Could not load the voice prompt: {exc}") from exc
        elif not ref_audio:
            raise gr.Error(
                "Voice Cloning needs a reference audio clip or a saved voice prompt (.pt)."
            )
    if mode_key == "design" and not (instruct and instruct.strip()):
        raise gr.Error("Voice Design requires an instruction, e.g. female, low pitch, british accent")

    try:
        wav, elapsed = generate_wav(
            text=text,
            ref_audio=ref_audio if (mode_key == "clone" and vc_prompt is None) else None,
            ref_text=ref_text if (mode_key == "clone" and vc_prompt is None) else None,
            instruct=instruct,
            voice_clone_prompt=vc_prompt,
            language=language,
            num_step=int(num_step or 32),
            guidance_scale=float(guidance_scale),
            t_shift=float(t_shift),
            denoise=bool(denoise),
            position_temperature=float(position_temperature),
            class_temperature=float(class_temperature),
            layer_penalty_factor=float(layer_penalty_factor),
            speed=float(speed) if speed else None,
            duration=float(duration) if duration else None,
            postprocess_output=bool(postprocess_output),
            preprocess_prompt=bool(preprocess_prompt),
            pad_duration=float(pad_duration),
            fade_duration=float(fade_duration),
            audio_chunk_duration=float(audio_chunk_duration),
            audio_chunk_threshold=float(audio_chunk_threshold),
            normalize_text=bool(normalize_text),
            seed=int(seed) if seed is not None else -1,
        )
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        raise gr.Error(f"Generation failed: {exc}") from exc

    sr = _sampling_rate()
    fmt = (output_format or "wav").lower()
    if fmt not in OUTPUT_FORMATS:
        raise gr.Error(f"Unsupported output format: {fmt}")
    target_sr = int(output_sample_rate or sr)
    out_wav = _resample(wav, sr, target_sr)
    stem = _safe_filename(filename_prefix) or "omnivoice"
    fd, out_path = tempfile.mkstemp(prefix=f"{stem}_", suffix=f".{fmt}")
    os.close(fd)
    try:
        _write_audio(out_wav, out_path, target_sr, fmt)
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        raise gr.Error(f"Could not write {fmt.upper()}: {exc}") from exc

    audio_sec = len(out_wav) / target_sr
    rtf = elapsed / audio_sec if audio_sec > 0 else 0.0
    lines = [
        "✅ Generation completed",
        f"⏱️ Generation time : {elapsed:.2f}s",
        f"🔊 Audio length     : {audio_sec:.2f}s",
        f"🎚️ Format / rate    : {fmt.upper()} @ {target_sr} Hz",
        f"⚡ RTF              : {rtf:.3f}",
    ]
    if LAST_SKIPPED:
        lines.append(f"⚠️ Ignored by this version: {', '.join(LAST_SKIPPED)}")

    if save_copy:
        saved = _save_copy(out_path, out_dir, prefix=mode_key)
        if saved:
            lines.append(f"💾 Saved to         : {saved}")

    return out_path, out_path, "\n".join(lines)


def ui_save_prompt(ref_audio, ref_text, save_prompt_copy, prompt_dir):
    if not ref_audio:
        raise gr.Error("Please provide a reference audio clip first.")
    model = get_model()
    kwargs = {"ref_audio": ref_audio}
    if ref_text and ref_text.strip():
        kwargs["ref_text"] = ref_text.strip()
    try:
        prompt = model.create_voice_clone_prompt(**kwargs)
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        raise gr.Error(f"Could not create the voice prompt: {exc}") from exc

    fd, path = tempfile.mkstemp(prefix="omnivoice_prompt_", suffix=".pt")
    os.close(fd)
    prompt.save(path)
    msg = ["✅ Voice prompt created (reusable across sessions)."]
    if save_prompt_copy:
        saved = _save_copy(path, prompt_dir, prefix="voice_prompt")
        if saved:
            msg.append(f"💾 Saved to: {saved}")
    return path, "\n".join(msg)


def _as_bool(value) -> bool:
    """Accept real booleans as well as strings such as "false" from JSON."""
    if isinstance(value, str):
        return value.strip().lower() not in ("", "0", "false", "no", "off")
    return bool(value)


def _item_id(item, idx: int) -> str:
    return str(item.get("id", f"sample_{idx:04d}")).replace("/", "_").replace("\\", "_")


def _audio_duration(path: str) -> float:
    try:
        info = sf.info(path)
        return info.frames / info.samplerate
    except Exception:
        try:
            data, sample_rate = sf.read(path)
            return len(data) / sample_rate
        except Exception:
            return 2.0


_estimator = None
_estimator_ready = False


def _duration_estimator():
    global _estimator, _estimator_ready
    if not _estimator_ready:
        _estimator_ready = True
        try:
            from omnivoice.utils.duration import RuleDurationEstimator

            _estimator = RuleDurationEstimator()
        except Exception:
            _estimator = None
    return _estimator


def _estimate_item_duration(item: dict) -> float:
    ref_audio = item.get("ref_audio")
    ref_dur = _audio_duration(ref_audio) if ref_audio else 0.0

    if item.get("duration") not in (None, 0, ""):
        try:
            return ref_dur + float(item["duration"])
        except (TypeError, ValueError):
            pass

    text = item.get("text") or ""
    estimator = _duration_estimator()
    if estimator is not None:
        try:
            generated = estimator.estimate_duration(
                text,
                item.get("ref_text") or "",
                ref_dur if ref_audio else 0.5,
                low_threshold=2.0,
            )
            return ref_dur + float(generated)
        except Exception:
            pass

    # Rough fallback: ~12 characters per second.
    return ref_dur + max(2.0, len(text) / 12.0)


def _pack_batches(pairs, batch_size, batch_duration):
    """Pack (index, item) pairs into batches, longest first."""
    if not pairs:
        return []
    ordered = sorted(pairs, key=lambda pair: _estimate_item_duration(pair[1]), reverse=True)
    size = int(batch_size or 0)
    limit = float(batch_duration or 0)

    if size > 0:
        return [ordered[i : i + size] for i in range(0, len(ordered), size)]
    if limit <= 0:
        size = 4
        return [ordered[i : i + size] for i in range(0, len(ordered), size)]

    batches, current, total = [], [], 0.0
    for pair in ordered:
        duration = _estimate_item_duration(pair[1])
        if duration > limit:
            batches.append([pair])
            continue
        if total + duration <= limit:
            current.append(pair)
            total += duration
        else:
            if current:
                batches.append(current)
            current, total = [pair], duration
    if current:
        batches.append(current)
    return batches


def _batch_defaults(num_step, speed, guidance_scale, t_shift, denoise,
                    postprocess_output, language, normalize_text) -> dict:
    return {
        "num_step": int(num_step or 32),
        "speed": speed,
        "guidance_scale": float(guidance_scale),
        "t_shift": float(t_shift),
        "denoise": _as_bool(denoise),
        "postprocess_output": _as_bool(postprocess_output),
        "language": language,
        "normalize_text": _as_bool(normalize_text),
        "preprocess_prompt": True,
        "position_temperature": 5.0,
        "class_temperature": 0.0,
        "layer_penalty_factor": 5.0,
        "pad_duration": 0.1,
        "fade_duration": 0.1,
        "audio_chunk_duration": 15.0,
        "audio_chunk_threshold": 30.0,
    }


def _generate_one(item: dict, defaults: dict, out_path: str, sample_rate: int):
    """Generate one item sequentially (honours all per-item overrides)."""
    vc_prompt = None
    prompt_path = item.get("voice_prompt") or item.get("voice_prompt_file")
    if prompt_path:
        vc_prompt = _load_voice_prompt(prompt_path)

    wav, elapsed = generate_wav(
        text=(item.get("text") or "").strip(),
        ref_audio=item.get("ref_audio"),
        ref_text=item.get("ref_text"),
        instruct=item.get("instruct"),
        voice_clone_prompt=vc_prompt,
        language=item.get("language", item.get("language_id", defaults["language"])),
        num_step=int(item.get("num_step", defaults["num_step"]) or defaults["num_step"]),
        guidance_scale=float(item.get("guidance_scale", defaults["guidance_scale"])),
        t_shift=float(item.get("t_shift", defaults["t_shift"])),
        denoise=_as_bool(item.get("denoise", defaults["denoise"])),
        position_temperature=float(
            item.get("position_temperature", defaults["position_temperature"])
        ),
        class_temperature=float(item.get("class_temperature", defaults["class_temperature"])),
        layer_penalty_factor=float(
            item.get("layer_penalty_factor", defaults["layer_penalty_factor"])
        ),
        speed=item.get("speed", defaults["speed"]),
        duration=item.get("duration"),
        postprocess_output=_as_bool(
            item.get("postprocess_output", defaults["postprocess_output"])
        ),
        preprocess_prompt=_as_bool(
            item.get("preprocess_prompt", defaults["preprocess_prompt"])
        ),
        pad_duration=float(item.get("pad_duration", defaults["pad_duration"])),
        fade_duration=float(item.get("fade_duration", defaults["fade_duration"])),
        audio_chunk_duration=float(
            item.get("audio_chunk_duration", defaults["audio_chunk_duration"])
        ),
        audio_chunk_threshold=float(
            item.get("audio_chunk_threshold", defaults["audio_chunk_threshold"])
        ),
        normalize_text=_as_bool(item.get("normalize_text", defaults["normalize_text"])),
        seed=item.get("seed"),
    )
    _write_wav(wav, out_path, sample_rate)
    return wav, elapsed


def _generate_batch(items, defaults: dict):
    """Run one true batched generation using the list-input API."""
    model = get_model()
    texts = [str(item.get("text", "")).strip() for item in items]
    langs = [
        (item.get("language", item.get("language_id", defaults["language"])) or None)
        for item in items
    ]
    refs = [item.get("ref_audio") for item in items]
    ref_texts = [item.get("ref_text") or None for item in items]
    instructs = [item.get("instruct") or None for item in items]
    durations = [item.get("duration") for item in items]
    speeds = [item.get("speed", defaults["speed"]) for item in items]

    kwargs = {
        "text": texts,
        "num_step": int(defaults["num_step"]),
        "guidance_scale": float(defaults["guidance_scale"]),
        "t_shift": float(defaults["t_shift"]),
        "denoise": bool(defaults["denoise"]),
        "position_temperature": float(defaults["position_temperature"]),
        "class_temperature": float(defaults["class_temperature"]),
        "layer_penalty_factor": float(defaults["layer_penalty_factor"]),
        "postprocess_output": bool(defaults["postprocess_output"]),
        "preprocess_prompt": bool(defaults["preprocess_prompt"]),
        "pad_duration": float(defaults["pad_duration"]),
        "fade_duration": float(defaults["fade_duration"]),
        "audio_chunk_duration": float(defaults["audio_chunk_duration"]),
        "audio_chunk_threshold": float(defaults["audio_chunk_threshold"]),
    }
    if any(lang is not None for lang in langs):
        kwargs["language"] = langs
    if any(ref is not None for ref in refs):
        kwargs["ref_audio"] = refs
    if any(text is not None for text in ref_texts):
        kwargs["ref_text"] = ref_texts
    if any(instr is not None for instr in instructs):
        kwargs["instruct"] = instructs
    if any(dur not in (None, 0) for dur in durations):
        kwargs["duration"] = durations
    if any(spd is not None for spd in speeds):
        kwargs["speed"] = speeds
    if defaults["normalize_text"]:
        kwargs["normalize_text"] = True

    kwargs = _filter_kwargs(model, kwargs)
    audios = model.generate(**kwargs)
    if not isinstance(audios, (list, tuple)):
        audios = [audios]
    if len(audios) != len(items):
        raise RuntimeError(
            f"model returned {len(audios)} audios for {len(items)} inputs"
        )
    return [_to_wav(audio) for audio in audios]


def ui_batch(
    jsonl_path,
    engine,
    batch_size,
    batch_duration,
    num_step,
    speed,
    guidance_scale,
    t_shift,
    denoise,
    postprocess_output,
    language,
    normalize_text,
    save_copy,
    out_dir,
    progress=gr.Progress(),
):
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
    sample_rate = _sampling_rate()
    defaults = _batch_defaults(
        num_step, speed, guidance_scale, t_shift, denoise,
        postprocess_output, language, normalize_text,
    )
    total = len(rows)
    done = 0

    valid = []
    for idx, item in enumerate(rows):
        if not (item.get("text") or "").strip():
            log.append(f"[{idx}] {_item_id(item, idx)}: skipped (no text)")
            done += 1
        else:
            valid.append((idx, item))
    if total:
        progress((done, total), desc="preparing")

    def run_sequential(pairs):
        nonlocal done
        for idx, item in pairs:
            item_id = _item_id(item, idx)
            text = (item.get("text") or "").strip()
            if not text:
                log.append(f"[{idx}] {item_id}: skipped (no text)")
            else:
                try:
                    out_path = str(workdir / f"{item_id}.wav")
                    wav, elapsed = _generate_one(item, defaults, out_path, sample_rate)
                    if save_copy:
                        _save_copy(out_path, out_dir, prefix=f"batch_{item_id}")
                    log.append(
                        f"[{idx}] {item_id}: ok "
                        f"({len(wav) / sample_rate:.2f}s, {elapsed:.1f}s)"
                    )
                except Exception as exc:  # noqa: BLE001
                    traceback.print_exc()
                    log.append(f"[{idx}] {item_id}: FAILED - {exc}")
            done += 1
            progress((done, total), desc=f"{done}/{total} - {item_id}")

    if str(engine).strip().lower().startswith("seq"):
        run_sequential(valid)
    else:
        # Voice-prompt items cannot be mixed into a list-input batch.
        prompt_pairs, batchable = [], []
        for idx, item in valid:
            if item.get("voice_prompt") or item.get("voice_prompt_file"):
                prompt_pairs.append((idx, item))
            else:
                batchable.append((idx, item))

        if prompt_pairs:
            log.append(
                f"ℹ️ {len(prompt_pairs)} item(s) with a voice_prompt "
                "will run sequentially."
            )
            run_sequential(prompt_pairs)

        clone_pairs = [p for p in batchable if p[1].get("ref_audio")]
        other_pairs = [p for p in batchable if not p[1].get("ref_audio")]

        batches = []
        for subset in (clone_pairs, other_pairs):
            batches.extend(_pack_batches(subset, batch_size, batch_duration))

        if batches:
            log.append(
                f"ℹ️ Batched engine: {len(batchable)} item(s) in {len(batches)} batch(es) "
                f"(batch_size={int(batch_size or 0)}, batch_duration={float(batch_duration or 0)})"
            )

        for batch in batches:
            items = [item for _, item in batch]
            try:
                started = time.time()
                audios = _generate_batch(items, defaults)
                elapsed = time.time() - started
                for (idx, item), wav in zip(batch, audios):
                    item_id = _item_id(item, idx)
                    out_path = str(workdir / f"{item_id}.wav")
                    _write_wav(wav, out_path, sample_rate)
                    if save_copy:
                        _save_copy(out_path, out_dir, prefix=f"batch_{item_id}")
                    log.append(
                        f"[{idx}] {item_id}: ok ({len(wav) / sample_rate:.2f}s, batched)"
                    )
                log.append(
                    f"⚡ batch of {len(batch)} done in {elapsed:.1f}s"
                )
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                log.append(
                    f"⚠️ Batch failed ({exc}); retrying {len(batch)} item(s) sequentially."
                )
                run_sequential(batch)
                continue
            done += len(batch)
            progress((done, total), desc=f"{done}/{total}")

    zip_path = workdir.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for wav_file in sorted(workdir.glob("*.wav")):
            zf.write(wav_file, arcname=wav_file.name)

    log.append(f"\n📦 {len(list(workdir.glob('*.wav')))} file(s) zipped.")
    return str(zip_path), "\n".join(log)

def ui_reload(model_id, device, dtype, asr_model_name, asr_device):
    global MODEL_ID, _device_pref, _dtype_pref, _asr_model_name, _asr_device
    model_id = (model_id or "").strip()
    if model_id:
        MODEL_ID = model_id
    _device_pref = (device or "auto").strip()
    _dtype_pref = (dtype or "auto").strip()
    _asr_model_name = (asr_model_name or "").strip() or None
    _asr_device = (asr_device or "").strip() or None
    try:
        get_model(force_reload=True)
        return "✅ Model loaded.\n\n" + system_info()
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        return f"❌ Load failed: {exc}"


def ui_apply_lora(lora_path):
    global _model
    lora_path = (lora_path or "").strip()
    if not lora_path:
        raise gr.Error("Please enter a LoRA adapter directory / path.")
    try:
        from omnivoice.utils.lora import load_lora_adapter
    except Exception as exc:  # noqa: BLE001
        raise gr.Error(f"LoRA support is not available in this install: {exc}") from exc
    try:
        new_model = load_lora_adapter(get_model(), lora_path)
        if new_model is not None:
            _model = new_model
        return f"✅ LoRA adapter applied: {lora_path}"
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        raise gr.Error(f"Could not apply the LoRA adapter: {exc}") from exc


def ui_merge_lora(base_model, lora_adapter, output_dir):
    """Merge a LoRA adapter into the base model and save a standalone checkpoint."""
    global _model, _model_device, _model_dtype
    base_model = (base_model or "").strip()
    lora_adapter = (lora_adapter or "").strip()
    output_dir = (output_dir or "").strip()
    if not base_model or not lora_adapter or not output_dir:
        raise gr.Error("Base model, LoRA adapter and output directory are all required.")

    try:
        import torch
        from transformers import AutoTokenizer

        from omnivoice.models.omnivoice import OmniVoice
        from omnivoice.utils.lora import load_lora_adapter
    except Exception as exc:  # noqa: BLE001
        raise gr.Error(
            "Merging a LoRA adapter needs the `peft` and `transformers` extras. "
            'Install with: pip install "omnivoice[lora]"'
        ) from exc

    try:
        from omnivoice.models.omnivoice import _resolve_model_path
    except Exception:  # noqa: BLE001
        _resolve_model_path = None

    # Free the in-memory inference model so the merge has room to work.
    _model = None
    _model_device = None
    _model_dtype = None
    gc.collect()
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass

    def _load_base():
        try:
            return OmniVoice.from_pretrained(base_model, train=True, dtype=torch.float32)
        except TypeError:
            try:
                return OmniVoice.from_pretrained(base_model, dtype=torch.float32)
            except TypeError:
                return OmniVoice.from_pretrained(base_model)

    try:
        model = _load_base()
        merged = load_lora_adapter(model, lora_adapter, merge=True)
        os.makedirs(output_dir, exist_ok=True)
        merged.save_pretrained(output_dir)

        # Prefer the tokenizer saved with the adapter (it may contain new tokens).
        tokenizer_source = (
            lora_adapter
            if os.path.exists(os.path.join(lora_adapter, "tokenizer_config.json"))
            else base_model
        )
        AutoTokenizer.from_pretrained(tokenizer_source).save_pretrained(output_dir)

        # Copy deployment files that are not part of the model state dict.
        if _resolve_model_path is not None:
            resolved_base = str(_resolve_model_path(base_model))
            for name in ("audio_tokenizer", "chat_template.jinja"):
                src = os.path.join(resolved_base, name)
                dst = os.path.join(output_dir, name)
                if os.path.exists(src) and not os.path.exists(dst):
                    if os.path.isdir(src):
                        shutil.copytree(src, dst)
                    else:
                        shutil.copy2(src, dst)
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        raise gr.Error(f"LoRA merge failed: {exc}") from exc

    files, total = [], 0
    for root, _dirs, names in os.walk(output_dir):
        for name in names:
            path = os.path.join(root, name)
            try:
                size = os.path.getsize(path)
            except OSError:
                size = 0
            total += size
            files.append((os.path.relpath(path, output_dir), size))

    lines = [
        "✅ LoRA merged into a standalone OmniVoice checkpoint.",
        f"📁 Output : {output_dir}",
        f"📦 Files  : {len(files)} ({total / 1e6:.1f} MB)",
        "",
        "The current in-memory model was unloaded to free memory;",
        "it will reload automatically on the next generation.",
        "",
        "Load the merged model with the field above, or run:",
        f"python app.py --model {output_dir}",
    ]
    for name, size in sorted(files)[:10]:
        lines.append(f"  - {name} ({size / 1e6:.1f} MB)")
    if len(files) > 10:
        lines.append(f"  ... and {len(files) - 10} more file(s)")
    return "\n".join(lines), gr.update(value=output_dir)


def ui_enable_flashinfer(use_cuda_graph):
    try:
        import torch

        if not torch.cuda.is_available():
            raise gr.Error("FlashInfer requires a CUDA GPU.")
    except ImportError:
        raise gr.Error("PyTorch is not available.") from None
    try:
        from omnivoice.models.omnivoice_flashinfer import apply_flashinfer
    except Exception as exc:  # noqa: BLE001
        raise gr.Error(
            "FlashInfer is not installed. Install it with:\n"
            "pip install flashinfer-python==0.6.15.post1 "
            '"flashinfer-jit-cache==0.6.15.post1+cu128" '
            "--extra-index-url https://flashinfer.ai/whl/cu128/"
        ) from exc
    try:
        apply_flashinfer(get_model(), enable_cuda_graph=bool(use_cuda_graph))
        suffix = " (CUDA graph enabled)" if use_cuda_graph else ""
        return f"✅ FlashInfer enabled{suffix}."
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        raise gr.Error(f"Could not enable FlashInfer: {exc}") from exc


def build_design_instruct(gender, age, pitch, style, accent, dialect) -> str:
    """Compose an OmniVoice `instruct` string from guided attributes."""
    parts = []
    for value in (gender, age, pitch, style, accent, dialect):
        if value and str(value).strip().lower() != "any":
            parts.append(str(value).strip())
    return ", ".join(parts)


def ui_apply_instruct(value) -> str:
    return (value or "").strip()


def ui_clear_instruct():
    return ("", "", *[gr.update(value="Any") for _ in range(6)])


def _append_snippet(text, snippet) -> str:
    """Append a snippet to the text, keeping a single separating space."""
    text = text or ""
    snippet = (snippet or "").strip()
    if not snippet:
        return text
    if not text.strip():
        return snippet
    separator = "" if text.endswith((" ", "\n")) else " "
    return f"{text}{separator}{snippet}"


def ui_insert_tag(text, tag) -> str:
    return _append_snippet(text, tag)


def ui_insert_pinyin(text, chars, pinyin) -> str:
    chars = (chars or "").strip()
    pinyin = (pinyin or "").strip().upper()
    if not chars or not pinyin:
        raise gr.Error("Enter both the Chinese character(s) and the pinyin with a tone number.")
    if not re.search(r"[1-5]", pinyin):
        raise gr.Error("Pinyin must include a tone number 1-5, e.g. ZHE2.")
    return _append_snippet(text, f"{chars}{pinyin}")


def ui_insert_phonemes(text, phonemes) -> str:
    phonemes = (phonemes or "").strip().upper()
    if not phonemes:
        raise gr.Error("Enter CMU phonemes, e.g. B EY1 S.")
    if not re.fullmatch(r"[A-Z0-9 ]+", phonemes):
        raise gr.Error("CMU phonemes must contain only uppercase letters, digits and spaces.")
    return _append_snippet(text, f"[{phonemes}]")


def ui_validate_text(text) -> str:
    text = text or ""
    messages = []

    tags = re.findall(r"\[([^\]]+)\]", text)
    unknown = [
        tag
        for tag in tags
        if tag not in _NONVERBAL_SET and not re.fullmatch(r"[A-Z0-9 ]+", tag)
    ]
    if unknown:
        messages.append("⚠️ Unknown tag(s): " + ", ".join(f"[{tag}]" for tag in unknown))
    elif tags:
        messages.append(f"✅ {len(tags)} inline tag(s) look valid.")

    pinyin = re.findall(r"[\u4e00-\u9fff]+[A-Z]+[1-5]", text)
    if pinyin:
        messages.append(f"✅ {len(pinyin)} pinyin annotation(s) detected.")

    if not messages:
        messages.append("No inline tags or pronunciation annotations found.")
    return "\n".join(messages)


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
**Voice cloning / voice design / auto voice TTS in 600+ languages — full inference controls**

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
                        language = gr.Dropdown(
                            choices=LANGUAGES,
                            value=None,
                            label="Language (optional)",
                            allow_custom_value=True,
                            info=(
                                f"{len(LANGUAGES)} languages available. Search by name, "
                                "or type a code such as en / bn / zh."
                            ),
                        )
                        text = gr.Textbox(
                            label="Text to speak",
                            lines=5,
                            placeholder="Type the sentence you want the model to speak...",
                        )
                        instruct = gr.Textbox(
                            label="Voice instruction (optional)",
                            placeholder="e.g. female, young adult, high pitch, british accent",
                            info=(
                                "Required for Voice Design. In Voice Cloning it is optional: "
                                "combining it with reference audio improves accent/dialect stability."
                            ),
                        )

                        with gr.Accordion("🎨 Voice design builder", open=False):
                            gr.Markdown(
                                "Pick attributes to compose the instruction. English accents apply "
                                "to English speech; Chinese dialects apply to Chinese speech. "
                                "Only one attribute per category is allowed."
                            )
                            with gr.Row():
                                design_gender = gr.Dropdown(
                                    ["Any"] + DESIGN_GENDERS, value="Any", label="Gender"
                                )
                                design_age = gr.Dropdown(
                                    ["Any"] + DESIGN_AGES, value="Any", label="Age"
                                )
                                design_pitch = gr.Dropdown(
                                    ["Any"] + DESIGN_PITCHES, value="Any", label="Pitch"
                                )
                            with gr.Row():
                                design_style = gr.Dropdown(
                                    ["Any"] + DESIGN_STYLES, value="Any", label="Style"
                                )
                                design_accent = gr.Dropdown(
                                    ["Any"] + DESIGN_ACCENTS, value="Any", label="English accent"
                                )
                                design_dialect = gr.Dropdown(
                                    DIALECT_CHOICES, value="Any", label="Chinese dialect"
                                )
                            gr.Markdown(
                                "Chinese dialect names are shown with English translations. "
                                "The original Chinese value is still sent to OmniVoice, so "
                                "generation is unchanged."
                            )
                            design_preview = gr.Textbox(
                                label="Preview", interactive=False,
                                placeholder="Select attributes above to build an instruction...",
                            )
                            with gr.Row():
                                design_apply = gr.Button("✅ Apply to instruction")
                                design_clear = gr.Button("Clear")

                        with gr.Accordion("🗣️ Pronunciation / non-verbal helper", open=False):
                            gr.Markdown(
                                "Insert expressive non-verbal tags or pronunciation overrides into "
                                "the text. Snippets are appended to the end of the text box."
                            )
                            with gr.Row():
                                tag_choice = gr.Dropdown(
                                    NONVERBAL_TAGS,
                                    value="[laughter]",
                                    label="Non-verbal tag",
                                )
                                tag_insert = gr.Button("➕ Insert tag")
                            gr.Markdown(
                                "**Chinese pinyin** — write the Chinese character(s) first, then "
                                "pinyin with a tone number (1–5), with no space between them. "
                                "The helper inserts them exactly as typed.\n\n"
                                "Example: `打ZHE2` = the Chinese character `打` + pinyin `ZHE2` "
                                "(tone 2).\n\n"
                                "**English CMU** — uppercase phonemes in brackets. "
                                "Example: `[B EY1 S]` = \"base\".\n\n"
                                "> Chinese characters and pinyin stay in their original form "
                                "because OmniVoice expects them; the English text only explains "
                                "the format."
                            )
                            with gr.Row():
                                pinyin_chars = gr.Textbox(
                                    label="Chinese character(s)",
                                    placeholder="e.g. 打 (a Chinese character)",
                                )
                                pinyin_tones = gr.Textbox(
                                    label="Pinyin + tone number",
                                    placeholder="e.g. ZHE2 (tone 2)",
                                )
                                pinyin_insert = gr.Button("➕ Insert pinyin")
                            with gr.Row():
                                cmu_phonemes = gr.Textbox(
                                    label="CMU phonemes", placeholder="e.g. B EY1 S"
                                )
                                cmu_insert = gr.Button("➕ Insert phonemes")
                            validate_btn = gr.Button("🔍 Validate text")
                            validate_status = gr.Textbox(
                                label="Validation", lines=3, interactive=False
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
                            with gr.Accordion("♻️ Reusable voice prompt (.pt)", open=False):
                                prompt_file = gr.File(
                                    label="Load a saved voice prompt",
                                    file_types=[".pt"],
                                    file_count="single",
                                    type="filepath",
                                )
                                save_prompt_copy = gr.Checkbox(
                                    value=False, label="Also save the .pt to a directory"
                                )
                                prompt_dir = gr.Textbox(
                                    value="/content/drive/MyDrive/OmniVoice_Outputs",
                                    label="Prompt save directory",
                                )
                                save_prompt_btn = gr.Button("💾 Create voice prompt from reference")
                                prompt_download = gr.File(label="⬇️ Voice prompt (.pt)")
                                prompt_status = gr.Textbox(
                                    label="Prompt status", lines=3, interactive=False
                                )

                        with gr.Group(visible=False) as design_group:
                            gr.Markdown(
                                "_Voice Design uses the **Voice instruction** field above. "
                                "Example: `female, young adult, high pitch, british accent`._"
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

                        with gr.Accordion("🧠 Advanced decoding", open=False):
                            gr.Markdown(
                                "Full `model.generate()` controls. Defaults match OmniVoice."
                            )
                            with gr.Row():
                                guidance_scale = gr.Slider(
                                    minimum=0.0, maximum=10.0, value=2.0, step=0.1,
                                    label="guidance_scale",
                                )
                                t_shift = gr.Slider(
                                    minimum=0.0, maximum=1.0, value=0.1, step=0.01,
                                    label="t_shift",
                                )
                            denoise = gr.Checkbox(value=True, label="denoise")
                            with gr.Row():
                                position_temperature = gr.Slider(
                                    minimum=0.0, maximum=20.0, value=5.0, step=0.1,
                                    label="position_temperature",
                                )
                                class_temperature = gr.Slider(
                                    minimum=0.0, maximum=2.0, value=0.0, step=0.05,
                                    label="class_temperature",
                                )
                            layer_penalty_factor = gr.Slider(
                                minimum=0.0, maximum=20.0, value=5.0, step=0.1,
                                label="layer_penalty_factor",
                            )
                            gr.Markdown("**Pre / post processing**")
                            with gr.Row():
                                postprocess_output = gr.Checkbox(
                                    value=True, label="postprocess_output (remove silence)"
                                )
                                preprocess_prompt = gr.Checkbox(
                                    value=True, label="preprocess_prompt (clean reference)"
                                )
                            with gr.Row():
                                pad_duration = gr.Slider(
                                    minimum=0.0, maximum=1.0, value=0.1, step=0.01,
                                    label="pad_duration",
                                )
                                fade_duration = gr.Slider(
                                    minimum=0.0, maximum=1.0, value=0.1, step=0.01,
                                    label="fade_duration",
                                )
                            gr.Markdown("**Long-form generation**")
                            with gr.Row():
                                audio_chunk_duration = gr.Slider(
                                    minimum=5.0, maximum=60.0, value=15.0, step=0.5,
                                    label="audio_chunk_duration",
                                )
                                audio_chunk_threshold = gr.Slider(
                                    minimum=0.0, maximum=300.0, value=30.0, step=1.0,
                                    label="audio_chunk_threshold",
                                )

                        with gr.Accordion("🎚️ Output format", open=False):
                            with gr.Row():
                                output_format = gr.Dropdown(
                                    OUTPUT_FORMATS,
                                    value="wav",
                                    label="Format",
                                )
                                output_sample_rate = gr.Dropdown(
                                    OUTPUT_SAMPLE_RATES,
                                    value=24000,
                                    label="Sample rate (Hz)",
                                    info="24000 = native model rate",
                                )
                            filename_prefix = gr.Textbox(
                                value="omnivoice",
                                label="Filename prefix",
                                placeholder="omnivoice",
                            )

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
                        out_file = gr.File(label="⬇️ Download audio")
                        status = gr.Textbox(label="Status", lines=7, interactive=False)

                mode.change(
                    ui_mode,
                    inputs=mode,
                    outputs=[clone_group, design_group, auto_group],
                )

                design_inputs = [
                    design_gender, design_age, design_pitch,
                    design_style, design_accent, design_dialect,
                ]
                for component in design_inputs:
                    component.change(
                        build_design_instruct,
                        inputs=design_inputs,
                        outputs=design_preview,
                    )
                design_apply.click(
                    ui_apply_instruct,
                    inputs=design_preview,
                    outputs=instruct,
                )
                design_clear.click(
                    ui_clear_instruct,
                    outputs=[
                        instruct, design_preview,
                        design_gender, design_age, design_pitch,
                        design_style, design_accent, design_dialect,
                    ],
                )

                tag_insert.click(
                    ui_insert_tag,
                    inputs=[text, tag_choice],
                    outputs=[text],
                )
                pinyin_insert.click(
                    ui_insert_pinyin,
                    inputs=[text, pinyin_chars, pinyin_tones],
                    outputs=[text],
                )
                cmu_insert.click(
                    ui_insert_phonemes,
                    inputs=[text, cmu_phonemes],
                    outputs=[text],
                )
                validate_btn.click(
                    ui_validate_text,
                    inputs=[text],
                    outputs=[validate_status],
                )

                save_prompt_btn.click(
                    ui_save_prompt,
                    inputs=[ref_audio, ref_text, save_prompt_copy, prompt_dir],
                    outputs=[prompt_download, prompt_status],
                )

                generate_btn.click(
                    ui_generate,
                    inputs=[
                        text, mode, language,
                        ref_audio, ref_text, prompt_file, instruct,
                        num_step, speed, duration,
                        guidance_scale, t_shift, denoise,
                        position_temperature, class_temperature, layer_penalty_factor,
                        postprocess_output, preprocess_prompt,
                        pad_duration, fade_duration,
                        audio_chunk_duration, audio_chunk_threshold,
                        normalize_text, seed,
                        save_copy, out_dir,
                        output_format, output_sample_rate, filename_prefix,
                    ],
                    outputs=[out_audio, out_file, status],
                )

            # ---------------------------- Batch ----------------------------- #
            with gr.Tab("📦 Batch (JSONL)"):
                gr.Markdown(
                    """
One JSON object per line. Only `id` and `text` are required; everything else is optional.

```json
{"id": "sample_001", "text": "Hello world"}
{"id": "sample_002", "text": "This is a cloned voice.", "ref_audio": "/content/drive/MyDrive/ref.wav", "ref_text": "..."}
{"id": "sample_003", "text": "This is a test.", "instruct": "male, british accent", "num_step": 16, "speed": 1.1}
```

Fields: `id`, `text`, `ref_audio`, `ref_text`, `voice_prompt`, `instruct`, `language` / `language_id`,
`num_step`, `guidance_scale`, `t_shift`, `denoise`, `position_temperature`, `class_temperature`,
`layer_penalty_factor`, `speed`, `duration`, `postprocess_output`, `preprocess_prompt`,
`pad_duration`, `fade_duration`, `audio_chunk_duration`, `audio_chunk_threshold`,
`normalize_text`, `seed`

> **Batched engine** uses the list-input `model.generate()` API. Per-item `text`, `ref_audio`,
> `ref_text`, `instruct`, `language`, `duration` and `speed` are supported. Other per-item
> decoding overrides are ignored in batched mode — use **Sequential** for those.
> Items with a `voice_prompt` always run sequentially.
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
                        batch_engine = gr.Radio(
                            ["Batched", "Sequential"],
                            value="Batched",
                            label="Engine",
                            info="Batched = true list-input generation; Sequential = one item at a time.",
                        )
                        with gr.Row():
                            batch_size = gr.Number(
                                value=0,
                                precision=0,
                                label="batch_size (0 = pack by duration)",
                            )
                            batch_duration = gr.Number(
                                value=120.0,
                                precision=0,
                                label="batch_duration (seconds)",
                            )
                        batch_num_step = gr.Slider(
                            minimum=8, maximum=64, value=32, step=1, label="Default num_step"
                        )
                        batch_speed = gr.Slider(
                            minimum=0.5, maximum=2.0, value=1.0, step=0.05,
                            label="Default speed",
                        )
                        batch_language = gr.Dropdown(
                            choices=LANGUAGES,
                            value=None,
                            label="Default language (optional)",
                            allow_custom_value=True,
                        )
                        batch_norm = gr.Checkbox(value=False, label="Normalize text")
                        with gr.Accordion("🧠 Advanced defaults", open=False):
                            batch_guidance = gr.Slider(
                                minimum=0.0, maximum=10.0, value=2.0, step=0.1,
                                label="guidance_scale",
                            )
                            batch_t_shift = gr.Slider(
                                minimum=0.0, maximum=1.0, value=0.1, step=0.01,
                                label="t_shift",
                            )
                            batch_denoise = gr.Checkbox(value=True, label="denoise")
                            batch_postprocess = gr.Checkbox(
                                value=True, label="postprocess_output"
                            )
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
                    inputs=[
                        batch_file, batch_engine, batch_size, batch_duration,
                        batch_num_step, batch_speed,
                        batch_guidance, batch_t_shift, batch_denoise, batch_postprocess,
                        batch_language, batch_norm, batch_save, batch_out_dir,
                    ],
                    outputs=[batch_zip, batch_log],
                )

            # ---------------------------- System ---------------------------- #
            with gr.Tab("🛠️ Engine / System"):
                info = gr.Textbox(label="Environment", lines=9, interactive=False)
                with gr.Accordion("🔁 Model / device / Whisper ASR", open=False):
                    gr.Markdown(
                        "Load a different checkpoint, choose device/dtype, or change the Whisper "
                        "model used to auto-transcribe reference audio. Reloading also resets "
                        "LoRA / FlashInfer."
                    )
                    model_id_box = gr.Textbox(
                        label="Model id or local checkpoint path",
                        value=MODEL_ID,
                        placeholder="k2-fsa/OmniVoice or /content/my_checkpoint",
                    )
                    with gr.Row():
                        device_box = gr.Dropdown(
                            ["auto", "cuda:0", "cuda:1", "cpu", "mps", "xpu"],
                            value="auto",
                            label="Device",
                            allow_custom_value=True,
                        )
                        dtype_box = gr.Dropdown(
                            ["auto", "fp16", "bf16", "fp32"],
                            value="auto",
                            label="dtype",
                        )
                    asr_model_name = gr.Textbox(
                        label="Whisper ASR model (optional)",
                        placeholder="openai/whisper-large-v3",
                    )
                    asr_device = gr.Textbox(
                        label="Whisper device (optional)",
                        placeholder="cuda:0 / cpu",
                    )
                    reload_btn = gr.Button("🔄 Load model")

                with gr.Accordion("🧩 LoRA adapter", open=False):
                    lora_path = gr.Textbox(
                        label="LoRA adapter directory / path",
                        placeholder="/content/drive/MyDrive/lora_checkpoint",
                    )
                    lora_btn = gr.Button("Apply LoRA adapter")

                with gr.Accordion("🧬 Merge LoRA into a checkpoint", open=False):
                    gr.Markdown(
                        "Merge a LoRA adapter into its base model and save a standalone "
                        "HuggingFace checkpoint that loads without PEFT. Requires "
                        '`pip install "omnivoice[lora]"`. The current model is unloaded first '
                        "to free memory, and reloads automatically on the next generation."
                    )
                    merge_base = gr.Textbox(
                        label="Base model (the adapter's init_from_checkpoint)",
                        value=MODEL_ID,
                    )
                    merge_adapter = gr.Textbox(
                        label="LoRA adapter directory",
                        placeholder="/content/drive/MyDrive/lora_checkpoint",
                    )
                    merge_out = gr.Textbox(
                        label="Output directory",
                        value="/content/drive/MyDrive/OmniVoice_Merged",
                    )
                    merge_btn = gr.Button("🧬 Merge and save")
                    merge_status = gr.Textbox(
                        label="Merge status", lines=10, interactive=False
                    )

                with gr.Accordion("⚡ FlashInfer acceleration", open=False):
                    gr.Markdown(
                        "Requires `flashinfer-python` and a CUDA GPU. "
                        "Recommended for batch=1; CUDA graphs help low-latency single-stream use."
                    )
                    fi_cuda_graph = gr.Checkbox(value=False, label="Enable CUDA graph")
                    fi_btn = gr.Button("Enable FlashInfer")

                adv_status = gr.Textbox(label="Engine status", lines=4, interactive=False)

                reload_btn.click(
                    ui_reload,
                    inputs=[model_id_box, device_box, dtype_box, asr_model_name, asr_device],
                    outputs=[info],
                )
                lora_btn.click(ui_apply_lora, inputs=[lora_path], outputs=[adv_status])
                merge_btn.click(
                    ui_merge_lora,
                    inputs=[merge_base, merge_adapter, merge_out],
                    outputs=[merge_status, model_id_box],
                )
                fi_btn.click(ui_enable_flashinfer, inputs=[fi_cuda_graph], outputs=[adv_status])

                gr.Markdown(
                    """
**Tips**
- Use a 3-10 second reference audio clip for the best results.
- In cross-lingual cloning, the accent comes from the reference audio language.
- If you hit OOM, lower `num_step` or restart the runtime.
- `duration` overrides `speed`; set `postprocess_output=False` if the output must match `duration` exactly.
- Long text is automatically chunked using `audio_chunk_duration` / `audio_chunk_threshold`.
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
    parser.add_argument("--model", default=None, help="override model id or local checkpoint")
    parser.add_argument("--device", default=None, help="auto, cuda:0, cuda:1, cpu, mps, xpu")
    parser.add_argument("--dtype", default=None, help="auto, fp16, bf16, fp32")
    parser.add_argument("--asr-model", default=None, help="Whisper ASR model id")
    parser.add_argument("--asr-device", default=None, help="Whisper ASR device, e.g. cuda:0 or cpu")
    parser.add_argument("--lora", default=None, help="apply a LoRA adapter before launching")
    args = parser.parse_args()

    global MODEL_ID, _device_pref, _dtype_pref, _asr_model_name, _asr_device
    if args.model:
        MODEL_ID = args.model
    if args.device:
        _device_pref = args.device
    if args.dtype:
        _dtype_pref = args.dtype
    if args.asr_model:
        _asr_model_name = args.asr_model
    if args.asr_device:
        _asr_device = args.asr_device

    if args.preload:
        try:
            get_model()
        except Exception:  # noqa: BLE001
            traceback.print_exc()

    if args.lora:
        try:
            ui_apply_lora(args.lora)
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
