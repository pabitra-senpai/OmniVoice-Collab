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
| 🎤 **Voice Cloning** | Clone a voice from a 3–10 second reference clip (transcript optional — Whisper can transcribe it) |
| 🎭 **Voice Design** | Describe a voice without any audio: `female, low pitch, british accent` |
| 🤖 **Auto Voice** | Let the model pick a voice on its own |
| 🎛️ **Fine control** | `num_step`, `speed`, `duration`, `seed`, and text normalization |
| 📦 **Batch** | Upload a JSONL file and get a zip of WAV files |
| 💾 **Drive save** | Automatically save every output to Google Drive (optional) |
| 🌐 **Full access** | `--share` gives a public `gradio.live` link usable from any device |
| 🔄 **Model reload** | Reload the model straight from the UI |

---

## 📁 Project structure

```
OmniVoice-Collab/
├── OmniVoice_Colab.ipynb   # ⭐ Colab notebook (self-contained — app.py is embedded)
├── app.py                  # Gradio app (also runs locally / on a server)
├── requirements.txt
├── examples/
│   └── sample.jsonl        # Example batch input
├── LICENSE                 # MIT (wrapper); OmniVoice itself is Apache-2.0
└── README.md
```

> The notebook is **self-contained**: you do not need to upload `app.py` separately to run it on Colab.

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

Optional fields: `ref_audio`, `ref_text`, `instruct`, `num_step`, `speed`, `duration`, `seed`, `normalize_text`.
Results are downloaded as a `.zip` containing one WAV per sample.

Use `examples/sample.jsonl` to try it out.

---

## ⚙️ Configuration

| Environment variable | Purpose |
| --- | --- |
| `OMNIVOICE_MODEL` | Use a different model id (default: `k2-fsa/OmniVoice`) |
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
