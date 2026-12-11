# 🎙️ OmniVoice-Collab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pabitra-senpai/OmniVoice-Collab/blob/main/OmniVoice_Colab.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![OmniVoice](https://img.shields.io/badge/Powered%20by-k2--fsa%2FOmniVoice-blue)](https://github.com/k2-fsa/OmniVoice)

**A ready-to-use package for running [OmniVoice](https://github.com/k2-fsa/OmniVoice) on Google Colab.**
Zero-shot TTS with voice cloning and voice design in 600+ languages — a Gradio web UI with a public share link, Google Drive export, and batch inference.

---

## ✨ Features

| Feature | Description |
| --- | --- |
| 🎤 **Voice Cloning** | Clone from a 3–10 second reference clip, or reuse a saved `.pt` voice prompt; optionally combine with `instruct` for stable accent/dialect |
| 🎭 **Voice Design** | Describe a voice without audio, or use the guided builder (gender, age, pitch, whisper, 10 English accents, 12 Chinese dialects with English translations) |
| 🤖 **Auto Voice** | Let the model pick a voice on its own |
| 🎛️ **Full decoding control** | `num_step`, `guidance_scale`, `t_shift`, `denoise`, `position_temperature`, `class_temperature`, `layer_penalty_factor` |
| ⏱️ **Duration / speed** | `speed`, fixed `duration`, plus `seed` and text normalization |
| 🧹 **Pre / post processing** | `postprocess_output`, `preprocess_prompt`, `pad_duration`, `fade_duration` |
| 📚 **Long-form generation** | `audio_chunk_duration` / `audio_chunk_threshold` |
| 🌍 **Language selection** | Official 646-language dropdown (search by name) or any language code (`en`, `bn`, `zh`, ...) |
| 🗣️ **Non-verbal & pronunciation** | Quick-insert `[laughter]` and 12 other tags, pinyin tone overrides (with English format help and examples), CMU phoneme overrides, plus inline validation |
| 🖥️ **Device / dtype / checkpoint** | Choose `cuda:N`, `cpu`, `mps`, `xpu`, `fp16`/`bf16`/`fp32`, and any HF id or local checkpoint |
| ♻️ **Voice prompt reuse** | `create_voice_clone_prompt` → save/load `.pt` across sessions |
| 🧩 **LoRA adapters** | Apply a LoRA checkpoint in-memory, or merge it into a standalone checkpoint (`omnivoice-merge-lora`) |
| ⚡ **FlashInfer** | Optional 2–2.9x acceleration, with CUDA-graph support |
| 🗣️ **ASR control** | Choose the Whisper model/device used for auto-transcription |
| 📦 **Batch** | True batched or sequential engine, duration-aware packing, per-item overrides → zip of WAVs |
| 🎚️ **Output format** | WAV / MP3 / FLAC / OGG, selectable sample rate (16–48 kHz), custom filename prefix |
| 💾 **Drive save** | Automatically save outputs and voice prompts to Google Drive |
| 🌐 **Remote access** | `--share` gives a public `gradio.live` link usable from any device |

---

## 📁 Project structure

```
OmniVoice-Collab/
├── OmniVoice_Colab.ipynb   # ⭐ Colab notebook (self-contained — app.py is embedded)
├── app.py                  # Gradio app (also runs locally / on a server)
├── evaluate.py             # Standalone evaluation helper (WER/CER, audio stats, official SIM-o/UTMOS)
├── train.py                # Data-prep + LoRA/full fine-tuning wrapper
├── configs/                # Training config templates (LoRA, full, data config)
├── docs/
│   └── TRAINING.md         # Training and data-preparation guide
├── data/
│   └── lang_id_name_map.tsv # Official OmniVoice language list (646 languages)
├── requirements.txt
├── examples/
│   ├── sample.jsonl        # Example batch input
│   ├── eval_manifest.jsonl # Example evaluation manifest
│   └── train_manifest.jsonl # Example fine-tuning manifest
├── LICENSE                 # MIT (wrapper); OmniVoice itself is Apache-2.0
└── README.md
```

> The notebook is **self-contained**: you do not need to upload `app.py` separately to run it on Colab.

---

## 🧠 Full inference controls

Every generation parameter from `OmniVoiceGenerationConfig` is exposed in the **Advanced decoding** panel:

| Group | Parameters |
| --- | --- |
| Decoding | `num_step`, `denoise`, `guidance_scale`, `t_shift` |
| Sampling | `position_temperature`, `class_temperature`, `layer_penalty_factor` |
| Duration | `speed`, `duration` |
| Pre/post | `preprocess_prompt`, `postprocess_output`, `pad_duration`, `fade_duration` |
| Long-form | `audio_chunk_duration`, `audio_chunk_threshold` |
| Other | `language`, `normalize_text`, `seed` |

The Single tab also has a **Voice design builder**: pick gender, age, pitch, style (whisper), an
English accent, or a Chinese dialect and click **Apply to instruction** to compose the `instruct`
string. English accents only affect English speech; Chinese dialects only affect Chinese speech.

The **Language** field is populated from the official `data/lang_id_name_map.tsv` (646 languages),
is searchable, and also accepts custom language codes. If the TSV is unavailable, the app falls
back to a built-in list of common languages.

### 🗣️ Non-verbal tags and pronunciation

The **Pronunciation / non-verbal helper** in the Single tab appends inline controls to the text:

- **Non-verbal tags** — `[laughter]`, `[sigh]`, `[confirmation-en]`, `[question-en]`,
  `[question-ah]`, `[question-oh]`, `[question-ei]`, `[question-yi]`, `[surprise-ah]`,
  `[surprise-oh]`, `[surprise-wa]`, `[surprise-yo]`, `[dissatisfaction-hnn]`.
- **Chinese pinyin** — enter characters and pinyin with a tone number; the helper joins them as
  `打ZHE2`.
- **English CMU phonemes** — enter uppercase phonemes; the helper wraps them as `[B EY1 S]`.
- **Validate text** — flags unknown tags and counts valid tags / pinyin annotations.

### 🎚️ Output format

The **Output format** accordion in the Single tab controls:

- **Format** — `wav`, `mp3`, `flac` or `ogg`.
- **Sample rate** — `24000` (native), or `16000`, `22050`, `32000`, `44100`, `48000` Hz. Resampling uses
  SciPy when available and a NumPy fallback otherwise.
- **Filename prefix** — the stem used for the generated file (sanitized automatically).

MP3 uses libsndfile's MP3 support when available; otherwise the app falls back to `ffmpeg`. If neither
is available, choose WAV, FLAC or OGG. Batch output is always a zip of WAV files.

### 🧬 Merging a LoRA adapter

The **Engine / System** tab can merge a LoRA adapter into a standalone checkpoint:

1. Set **Base model** to the checkpoint the adapter was trained from.
2. Set **LoRA adapter directory** to the folder containing `adapter_config.json`.
3. Set **Output directory** (for example on Google Drive) and click **Merge and save**.

The result is a normal HuggingFace checkpoint (`config.json`, `model.safetensors`, tokenizer,
`audio_tokenizer`, `chat_template.jinja`) that loads with `from_pretrained()` or `--model`. Merging
uses fp32 and unloads the current model to free memory; the model reloads on the next generation.
Requires `pip install "omnivoice[lora]"`.

### 🎭 Character voice prompt library

For repeated AI-character voice cloning, save one reusable voice prompt per character instead of
uploading reference audio every time.

1. **Pick a clean reference** — 8–12 seconds of dry speech with no music, SFX or echo.
2. **Create the prompt** — in the Single tab, select **Voice Cloning**, upload the clip, and click
   **Create voice prompt from reference**. Save it as `characters/<name>.pt` (for example on Drive).
3. **Lock the style** — set **Voice instruction** (e.g. `female, young adult, soft, british accent`).
   It is combined with the saved prompt.
4. **Generate a batch** — list one JSON object per line, pointing `voice_prompt` at the saved file:

   ```json
   {"id": "ep01_001", "text": "First line.", "voice_prompt": "characters/hero.pt", "instruct": "female, young adult, soft"}
   {"id": "ep01_002", "text": "Second line.", "voice_prompt": "characters/hero.pt"}
   ```

5. **Check the result** — run `python evaluate.py --manifest ... --wav-dir ...` to inspect WER/CER
   and audio stats. If the same character drifts across lines, consider LoRA fine-tuning.

> Tips: try 2–3 reference clips and keep the best; `preprocess_prompt=True` and `denoise=True` help;
> in cross-lingual cloning the accent follows the reference audio's language.

The **Engine / System** tab also provides:

- **Model / device / dtype** — load any HF id or local checkpoint on `cuda:N`, `cpu`, `mps` or `xpu`, in `fp16` / `bf16` / `fp32`.
- **Reusable voice prompts** — create a `.pt` from a reference clip and load it later (`create_voice_clone_prompt` / `VoiceClonePrompt.load`).
- **Whisper ASR** — set `asr_model_name` / `asr_device` and reload.
- **LoRA** — apply an adapter with `load_lora_adapter`.
- **Merge LoRA** — merge an adapter into the base model and save a standalone checkpoint that loads
  without PEFT, identical to `omnivoice-merge-lora`. Requires `pip install "omnivoice[lora]"`.
- **FlashInfer** — enable accelerated kernels and optional CUDA graphs.

If your installed OmniVoice version does not support a particular keyword, the app automatically drops it and shows a warning instead of crashing.

Install the optional extras:

```bash
pip install "omnivoice[tn]"          # number/text normalization
# FlashInfer (NVIDIA; pick the index matching your CUDA, e.g. cu128):
pip install flashinfer-python==0.6.15.post1 "flashinfer-jit-cache==0.6.15.post1+cu128" \
    --extra-index-url https://flashinfer.ai/whl/cu128/
```

---

## ✅ Feature coverage

The table below is available from the Gradio UI. Training and evaluation are separate
command-line helpers (see [Training](docs/TRAINING.md) and [Evaluation](#-evaluation)).

| Area | Supported |
|---|---|
| TTS modes | Voice Cloning, Voice Design, Auto Voice |
| Cloning inputs | Reference audio, reference transcript, reusable `.pt` prompt |
| Combined control | `ref_audio` + `instruct` together |
| Voice design | Guided builder (gender, age, pitch, whisper, 10 accents, 12 dialects) |
| Languages | 646-language searchable dropdown + custom codes |
| Decoding | `num_step`, `guidance_scale`, `t_shift`, `denoise`, temperatures, layer penalty |
| Duration / speed | `speed`, fixed `duration`, `seed`, `normalize_text` |
| Long form | `audio_chunk_duration` / `audio_chunk_threshold` |
| Pre / post | `preprocess_prompt`, `postprocess_output`, `pad_duration`, `fade_duration` |
| Inline control | Non-verbal tags, pinyin tone overrides, CMU phonemes, validation |
| Output | WAV / MP3 / FLAC / OGG, 16–48 kHz, custom filename prefix |
| Batch | True batched or sequential engine, duration-aware packing, per-item overrides |
| Adapters | Apply LoRA in memory, merge to a standalone checkpoint |
| Acceleration | FlashInfer + optional CUDA graphs |
| Runtime | Device / dtype / checkpoint selection, Whisper ASR model/device |
| Persistence | Google Drive save for audio and voice prompts |

The following official workflows are provided as command-line helpers (not in the UI):

| Workflow | Tool |
|---|---|
| Full fine-tuning | `train.py full` (calls `omnivoice.cli.train` via `accelerate`) |
| LoRA fine-tuning | `train.py lora` (`omnivoice[lora]` configs) |
| Data preparation / tokenization | `train.py prepare` (calls `omnivoice.scripts.extract_audio_tokens`) |
| Evaluation (WER, SIM-o, UTMOS) | `evaluate.py` helper + `omnivoice[eval]` |
| Multi-GPU batched inference | `omnivoice-infer-batch`, `accelerate launch` |
| Standalone CLIs | `omnivoice-infer`, `omnivoice-infer-batch`, `omnivoice-merge-lora`, `omnivoice-demo` |

---

## 🚀 Run on Google Colab (easiest)

### Option 1 — Upload the notebook
1. Open [Google Colab](https://colab.research.google.com/) → **File → Upload notebook** → `OmniVoice_Colab.ipynb`.
2. **Runtime → Change runtime type → T4 GPU**.
3. Run the cells from top to bottom (`Shift + Enter`).
4. The last cell prints `Running on public URL: https://....gradio.live` — open that link.

### Option 2 — Straight from GitHub
1. Push this folder to GitHub (see below).
2. Open:
   `https://colab.research.google.com/github/pabitra-senpai/OmniVoice-Collab/blob/main/OmniVoice_Colab.ipynb`
3. Select the GPU and run the cells as above.

### Publish to GitHub
```bash
cd OmniVoice-Collab
git init
git add .
git commit -m "OmniVoice Colab studio"
gh repo create OmniVoice-Collab --public --source=. --push
# Or with an existing repo:
# git remote add origin https://github.com/pabitra-senpai/OmniVoice-Collab.git
# git branch -M main && git push -u origin main
```
The "Open in Colab" badge in this README is already set to the `pabitra-senpai` username.

---

## 💻 Run locally / on your own server

```bash
# 1. Install a CUDA-enabled PyTorch first (if you have a GPU)
pip install torch --index-url https://download.pytorch.org/whl/cu121

# 2. Install the rest
pip install -r requirements.txt

# 3. Run
python app.py                 # http://localhost:7860
python app.py --share         # public link
python app.py --preload       # load the model upfront
python app.py --device cuda:0 --dtype bf16
python app.py --model /path/to/checkpoint
python app.py --lora /path/to/adapter
python app.py --port 8001
```

On Apple Silicon the app automatically selects `mps`. For Intel Arc GPUs you can add `xpu` support to the device handling in `app.py`.

---

## 🧪 Batch JSONL format

One JSON object per line. Only `id` and `text` are required:

```json
{"id": "sample_001", "text": "Hello world"}
{"id": "sample_002", "text": "This is a cloned voice.", "ref_audio": "/content/drive/MyDrive/ref.wav", "ref_text": "Reference transcript"}
{"id": "sample_003", "text": "This is a test.", "instruct": "male, british accent", "num_step": 16, "speed": 1.1}
```

Optional fields: `ref_audio`, `ref_text`, `voice_prompt`, `instruct`, `language` / `language_id`,
`num_step`, `guidance_scale`, `t_shift`, `denoise`, `position_temperature`, `class_temperature`,
`layer_penalty_factor`, `speed`, `duration`, `postprocess_output`, `preprocess_prompt`,
`pad_duration`, `fade_duration`, `audio_chunk_duration`, `audio_chunk_threshold`,
`normalize_text`, `seed`.
Results are downloaded as a `.zip` containing one WAV per sample.

### Batch engines

- **Batched** (default) uses the list-input `model.generate()` API. Set `batch_size` for a fixed
  number of samples per batch, or leave it at `0` and pack samples by `batch_duration` (seconds).
  Samples are sorted longest-first, and voice-cloning / non-cloning items are batched separately.
- **Sequential** runs one item at a time and honours every per-item override.

In batched mode, per-item `text`, `ref_audio`, `ref_text`, `instruct`, `language`, `duration` and
`speed` are supported. Other per-item decoding overrides are ignored — use Sequential for those.
Items with a `voice_prompt` always run sequentially. If a batch fails, the app automatically
retries its items one by one.

Use `examples/sample.jsonl` to try it out.

---

## 📏 Evaluation

`evaluate.py` is a standalone helper; the Gradio UI stays focused on generation. It has three modes.

### Lightweight mode (no GPU)

Evaluate a folder of generated WAVs against a JSONL manifest and write `report.md` + `report.json`:

```bash
python evaluate.py --manifest examples/eval_manifest.jsonl --wav-dir outputs --out-dir eval_report
```

Manifest fields: `id`, `text` (reference), and optionally `wav`, `asr_text` / `hypothesis`,
`ref_audio`, `language`.

- **WER / CER** — computed from `asr_text`, or Whisper transcribes the WAV when `--asr-model` is
  given. CER is used automatically for CJK text.
- **Audio stats** — duration, RMS, peak, clipping and silence ratios.

```bash
python evaluate.py --manifest outputs/manifest.jsonl --wav-dir outputs \
    --asr-model openai/whisper-small --device cpu --metric auto
```

### Official mode (SIM-o + UTMOS)

Delegates to the official `omnivoice.eval.*` modules and the released evaluation models:

```bash
pip install "omnivoice[eval]"
python evaluate.py --official-test-set seedtts_en \
    --wav-dir results/seedtts_en \
    --test-list download/tts_eval_datasets/seedtts_test_en.jsonl \
    --eval-model-dir download/tts_eval_models \
    --out-dir eval_report --run
```

Supported test sets: `librispeech_pc`, `seedtts_en`, `seedtts_zh`, `minimax`, `fleurs`. Without
`--run` it only prints the commands. SIM-o (speaker similarity) and UTMOS (naturalness) require
CUDA; WER is computed by the official ASR modules.

### Demo mode (no data)

```bash
python evaluate.py --demo
```

It creates synthetic WAVs, runs the lightweight pipeline, and prints a summary — useful to see the
report format. Lower WER/CER is better; higher SIM-o and UTMOS are better.

---

## 🏋️ Training and data preparation

`train.py` wraps the official OmniVoice training pipeline — it validates your data, generates
configs and calls the official scripts. It does **not** reimplement tokenization or training, and
it is **not** part of the Gradio app because training is a long-running GPU job.

Read the full guide in [`docs/TRAINING.md`](docs/TRAINING.md). Quick start:

```bash
python train.py check                    # GPU / dependency check

python train.py prepare \                # validate + tokenize + data_config.json
    --input data/character.jsonl \
    --output-dir data/tokens \
    --dev-ratio 0.05 --nj-per-gpu 1

python train.py lora \                    # LoRA fine-tuning (recommended)
    --data-config data/tokens/data_config.json \
    --output-dir exp/character_lora --gpus 0 --steps 2000
```

Input manifest (one object per line):

```json
{"id": "sample_001", "audio_path": "/data/audio/001.wav", "text": "Hello world", "language_id": "en"}
```

- **LoRA** trains a small adapter (~3–5% of parameters) and is enough for a single character voice.
- **Full fine-tuning** (`train.py full`) updates all weights; use it for large datasets or new
  languages and preferably several GPUs.
- Add `--dry-run` to any command to print the exact official commands without running them.
- After training, apply the adapter in **Engine / System → LoRA adapter** or merge it to a
  standalone checkpoint, then evaluate with `evaluate.py`.

---

## ⚙️ Configuration

| Environment variable | Purpose |
| --- | --- |
| `OMNIVOICE_MODEL` | Use a different model id or local checkpoint (default: `k2-fsa/OmniVoice`) |
| `OMNIVOICE_DEVICE` | `auto`, `cuda:0`, `cuda:1`, `cpu`, `mps`, `xpu` |
| `OMNIVOICE_DTYPE` | `auto`, `fp16`, `bf16`, `fp32` |
| `OMNIVOICE_ASR_MODEL` | Whisper model used for auto-transcription |
| `OMNIVOICE_ASR_DEVICE` | Whisper device, e.g. `cuda:0` or `cpu` |
| `HF_ENDPOINT` | HuggingFace mirror, e.g. `https://hf-mirror.com` |
| `HF_HOME` | Model cache location (keep it on Drive to avoid re-downloading) |
| `GRADIO_ANALYTICS_ENABLED` | Defaults to `False` |

---

## 🩺 Troubleshooting

| Problem | Fix |
| --- | --- |
| `CUDA out of memory` | Set `num_step` to 16, use a smaller batch, then **Runtime → Restart session** |
| Model download is very slow | Set `os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"` |
| No public link | Make sure `--share` is present and let the launch cell run to completion |
| Gradio error | `pip install -q "gradio>=4.44,<6"` |
| `soundfile` error | `pip install -q soundfile` |
| Colab disconnects | Sessions end when idle; keep outputs saved to Drive |

---

## ⚠️ Responsible use

OmniVoice is a research project and is not an official Xiaomi product. **Cloning a person's voice without consent, voice impersonation, fraud, or scams are strictly prohibited.** Use it only for lawful and ethical purposes. The model and weights belong to their original authors and are released under **Apache-2.0**.

---

## 🙏 Credits

- Model and original code: [k2-fsa/OmniVoice](https://github.com/k2-fsa/OmniVoice) (Apache-2.0)
- This wrapper / UI: MIT License
