# 🎙️ OmniVoice-Collab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pabitra-senpai/OmniVoice-Collab/blob/main/OmniVoice_Colab.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![OmniVoice](https://img.shields.io/badge/Powered%20by-k2--fsa%2FOmniVoice-blue)](https://github.com/k2-fsa/OmniVoice)

**Google Colab-এ [OmniVoice](https://github.com/k2-fsa/OmniVoice) চালানোর রেডি-টু-ইউজ প্যাকেজ।**
৬০০+ ভাষায় ভয়েস ক্লোনিং, ভয়েস ডিজাইন ও অটো-ভয়েস TTS — একটা Gradio ওয়েব UI, পাবলিক শেয়ার লিংক, Google Drive সেভ এবং ব্যাচ ইনফারেন্সসহ।

---

## ✨ ফিচার

| ফিচার | বিবরণ |
| --- | --- |
| 🎤 **Voice Cloning** | ৩–১০ সেকেন্ডের রেফারেন্স অডিও থেকে কণ্ঠ নকল (ট্রান্সক্রিপ্ট ঐচ্ছিক — Whisper নিজেই করবে) |
| 🎭 **Voice Design** | অডিও ছাড়াই বর্ণনা দিয়ে কণ্ঠ: `female, low pitch, british accent` |
| 🤖 **Auto Voice** | কোনো প্রম্পট ছাড়াই মডেল নিজে কণ্ঠ বেছে নেবে |
| 🎛️ **Fine control** | `num_step`, `speed`, `duration`, `seed`, সংখ্যা/টেক্সট normalization |
| 📦 **Batch** | JSONL ফাইল আপলোড করে একসাথে অনেক টেক্সট → এক zip-এ সব WAV |
| 💾 **Drive save** | প্রতিটি আউটপুট Google Drive-এ অটো সেভ (ঐচ্ছিক) |
| 🌐 **Full access** | `--share` দিয়ে পাবলিক `gradio.live` লিংক — যেকোনো ডিভাইস থেকে ব্যবহার |
| 🔄 **Model reload** | UI থেকেই মডেল রিলোড |

---

## 📁 ফাইল স্ট্রাকচার

```
OmniVoice-Collab/
├── OmniVoice_Colab.ipynb   # ⭐ Colab নোটবুক (self-contained — app.py এমবেড করা)
├── app.py                  # Gradio অ্যাপ (লোকাল/সার্ভারেও চলবে)
├── requirements.txt
├── examples/
│   └── sample.jsonl        # ব্যাচ টেস্টের উদাহরণ
├── LICENSE                 # MIT (wrapper); OmniVoice নিজে Apache-2.0
└── README.md
```

> নোটবুকটি **self-contained** — `app.py` আলাদা করে আপলোড না করেও Colab-এ চলবে।

---

## 🚀 Google Colab-এ চালানো (সবচেয়ে সহজ)

### উপায় ১ — নোটবুক আপলোড করে
1. [Google Colab](https://colab.research.google.com/) খুলুন → **File → Upload notebook** → `OmniVoice_Colab.ipynb`।
2. **Runtime → Change runtime type → T4 GPU**।
3. সেলগুলো উপর থেকে নিচে চালান (`Shift + Enter`)।
4. শেষ সেলে `Running on public URL: https://....gradio.live` লিংক আসবে — ওটা খুলুন।

### উপায় ২ — GitHub থেকে সরাসরি
1. এই ফোল্ডারটা GitHub-এ পুশ করুন (নিচে দেখুন)।
2. ব্রাউজারে খুলুন:
   `https://colab.research.google.com/github/pabitra-senpai/OmniVoice-Collab/blob/main/OmniVoice_Colab.ipynb`
3. উপরের মতো GPU সিলেক্ট করে সেল চালান।

### GitHub-এ পাবলিশ
```bash
cd OmniVoice-Collab
git init
git add .
git commit -m "OmniVoice Colab studio"
gh repo create OmniVoice-Collab --public --source=. --push
# অথবা GitHub-এ নতুন repo বানিয়ে:
# git remote add origin https://github.com/pabitra-senpai/OmniVoice-Collab.git
# git branch -M main && git push -u origin main
```
README-র "Open in Colab" ব্যাজ ইতিমধ্যেই `pabitra-senpai` ইউজারনেমে সেট করা আছে।

---

## 💻 লোকাল / নিজের সার্ভারে

```bash
# ১. CUDA-enabled PyTorch আগে ইনস্টল করুন (GPU থাকলে)
pip install torch --index-url https://download.pytorch.org/whl/cu121

# ২. বাকি ডিপেন্ডেন্সি
pip install -r requirements.txt

# ৩. চালান
python app.py                 # http://localhost:7860
python app.py --share         # পাবলিক লিংক
python app.py --preload       # মডেল আগেই লোড
python app.py --port 8001
```

Apple Silicon হলে `app.py` নিজেই `mps` ডিটেক্ট করবে; Intel Arc-এর জন্য `OMNIVOICE_MODEL`/device হ্যান্ডলিং কোডে `xpu` যোগ করা যাবে।

---

## 🧪 Batch JSONL ফরম্যাট

প্রতি লাইনে একটা JSON object। শুধু `id` আর `text` বাধ্যতামূলক:

```json
{"id": "sample_001", "text": "Hello world"}
{"id": "sample_002", "text": "আমার সোনার বাংলা", "ref_audio": "/content/drive/MyDrive/ref.wav", "ref_text": "রেফারেন্স ট্রান্সক্রিপ্ট"}
{"id": "sample_003", "text": "This is a test.", "instruct": "male, british accent", "num_step": 16, "speed": 1.1}
```

ঐচ্ছিক ফিল্ড: `ref_audio`, `ref_text`, `instruct`, `num_step`, `speed`, `duration`, `seed`, `normalize_text`।
ফলাফল একটা `.zip`-এ ডাউনলোড হবে (প্রতি স্যাম্পল আলাদা WAV)।

`examples/sample.jsonl` দিয়ে টেস্ট করতে পারবেন।

---

## ⚙️ কনফিগারেশন

| এনভায়রনমেন্ট ভেরিয়েবল | কাজ |
| --- | --- |
| `OMNIVOICE_MODEL` | অন্য মডেল আইডি (ডিফল্ট `k2-fsa/OmniVoice`) |
| `HF_ENDPOINT` | HuggingFace মিরর, যেমন `https://hf-mirror.com` |
| `HF_HOME` | মডেল ক্যাশের লোকেশন (Drive-এ রাখলে বারবার ডাউনলোড লাগে না) |
| `GRADIO_ANALYTICS_ENABLED` | ডিফল্ট `False` |

---

## 🩺 ট্রাবলশুটিং

| সমস্যা | সমাধান |
| --- | --- |
| `CUDA out of memory` | `num_step` ১৬ করুন, ব্যাচ ছোট করুন, **Runtime → Restart session** |
| মডেল ডাউনলোড খুব ধীর | `os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"` |
| পাবলিক লিংক আসছে না | লঞ্চ সেলে `--share` আছে কিনা দেখুন; সেল পুরো চলতে দিন |
| Gradio error | `pip install -q "gradio>=4.44,<6"` |
| `soundfile` error | `pip install -q soundfile` |
| Colab ডিসকানেক্ট | সেশন শেষে ডিসকানেক্ট হয়; আউটপুট Drive-এ সেভ রাখুন |

---

## ⚠️ নৈতিক ব্যবহার

OmniVoice একটি রিসার্চ প্রজেক্ট, Xiaomi-র অফিসিয়াল প্রোডাক্ট নয়। **অনুমতি ছাড়া কারো কণ্ঠ নকল করা, ভয়েস ইম্পারসোনেশন, প্রতারণা বা স্ক্যাম করা সম্পূর্ণ নিষিদ্ধ।** স্থানীয় আইন ও নৈতিকতা মেনে দায়িত্বশীলভাবে ব্যবহার করুন। মডেল ও ওয়েটের স্বত্ব এর মূল লেখকদের; OmniVoice নিজে **Apache-2.0** লাইসেন্সে মুক্ত।

---

## 🙏 ক্রেডিট

- মডেল ও মূল কোড: [k2-fsa/OmniVoice](https://github.com/k2-fsa/OmniVoice) (Apache-2.0)
- এই র‍্যাপার/UI: MIT License
