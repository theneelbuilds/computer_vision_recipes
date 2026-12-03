# Meme search — Kaggle runbook

Everything below runs on a **free Kaggle notebook: GPU T4 × 2, Internet ON**.
Use a Python cell for `!` commands; in a terminal, drop the leading `!`.

> **Before you run this on Kaggle:** the notebook clones your GitHub repo, so the
> fixes in this working tree must be pushed first. From your Mac:
>
> ```bash
> cd /Users/neelcontractor/Projects/computer-vision-recipes
> git add meme_search KAGGLE_TRAIN.md meme_search_kaggle.ipynb
> git commit -m "Fix meme_search data, eval and export pipeline"
> git push
> ```
>
> If you prefer not to push, upload the repo folder as a Kaggle Dataset and copy
> it into `/kaggle/working` instead of cloning.

---

## First: what went wrong in your first run

Your checkpoint and web demo work, but the data was incomplete:

| Thing | Your run | Needed |
|---|---|---|
| Raw images extracted | ~1,642 (partial unzip) | **6,416** |
| Text removed (`out/clean`) | **1,231** | 6,416 (full) or 1,231 + 559 test (fast) |
| Test split cleaned | **0 / 559** | **559 / 559** |
| `train_clip.py` "test" metrics | actually evaluated on **trainval** (silent fallback) | real 559-image test split |
| Training images | ~731 (after 500 val) | 5,323 (full) |
| Epochs / batch | 3 / 32 | 10 / 128 |

The MemeCap GitHub repo contains **annotations only** — the images are a separate
1.7 GB zip on Google Drive. That is why only part of the data was processed.

The `README.md` numbers (34.8 meaning / 93.2 literal R@10) are from the author's
full-data run, not from your 731-image, 3-epoch run.

---

## Before the notebook: get the images in

### Option A — Kaggle Dataset (recommended, reliable)

You already have `memes.zip` (1.69 GB) locally.

1. Kaggle → **Datasets** → **New Dataset**.
2. Upload `/Users/neelcontractor/Projects/computer-vision-recipes/memes.zip`.
3. Name it e.g. `memecap-images` (private is fine).
4. In the notebook: **Add Input → Your Datasets → memecap-images**.

It will appear at `/kaggle/input/memecap-images/memes.zip`.

### Option B — Google Drive

```python
!pip install -q gdown
!gdown --id 1o1IB6am0HdYS58CEOmmxra3WjJkrn-M1 -O memes.zip
```

Google Drive can hit its download quota; Option A is safer.

### Optional: reuse your existing 1,231 cleaned images (fast path)

Upload `meme_search_results.zip` (1.8 GB) as another Kaggle Dataset, e.g.
`meme-search-results`. It contains `meme_search/out/clean`, `out/layout`,
`labels/` and the old web assets (not the checkpoint — the fast path retrains).

---

## Choose a path

| Path | Time on T4 × 2 | What you get |
|---|---|---|
| **Fast** | ~30–45 min | Reuse 1,231 trainval clean + clean only the 559 test images. Valid test metrics, decent demo. |
| **Full** (recommended) | ~2.5–4 h | Clean all 6,416, train on 5,323, best quality. |

Both paths use the same commands below; only the `remove_text.py` step differs.

---

## Step 1 — clone + install

```python
!git clone https://github.com/theneelbuilds/computer_vision_recipes.git || (cd computer_vision_recipes && git pull)
%cd computer_vision_recipes

# Do NOT reinstall torch on Kaggle; the preinstalled CUDA build is fine.
!pip install -q -r meme_search/requirements.txt

import torch
print("torch", torch.__version__, "| GPUs:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i))
```

You should see 2 × Tesla T4.

---

## Step 2 — annotations, images, LaMa

```python
import glob, os, subprocess

os.makedirs("meme_search/raw", exist_ok=True)

# MemeCap annotations (no images in this repo)
if not os.path.exists("meme_search/raw/meme-cap/data/memes-trainval.json"):
    subprocess.run(
        ["git", "clone", "--depth", "1",
         "https://github.com/eujhwang/meme-cap.git", "meme_search/raw/meme-cap"],
        check=True,
    )

# Images: your Kaggle dataset may contain either an unzipped memes/ folder
# or a memes.zip. Handle both, and link instead of copying 1.7 GB.
target = "meme_search/raw/memes"
memes_dirs = [p for p in glob.glob("/kaggle/input/**/memes", recursive=True)
              if os.path.isdir(p)]
memes_zips = glob.glob("/kaggle/input/**/memes.zip", recursive=True)

if os.path.exists(target):
    print("already present:", target)
elif memes_dirs:
    os.symlink(memes_dirs[0], target)
    print("symlinked", memes_dirs[0], "->", target)
elif memes_zips:
    subprocess.run(["unzip", "-q", "-o", memes_zips[0], "-d", "meme_search/raw"], check=True)
    print("unzipped", memes_zips[0])
else:
    raise FileNotFoundError("No memes/ folder or memes.zip under /kaggle/input")

# LaMa inpainting weights (~205 MB)
!mkdir -p meme_search/models
!wget -q -O meme_search/models/big-lama.pt https://huggingface.co/fashn-ai/LaMa/resolve/main/big-lama.pt
```

Verify before spending GPU time:

```python
import os, json
imgs = [f for f in os.listdir("meme_search/raw/memes")
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))]
print("images:", len(imgs))                     # must be 6416
for s in ("trainval", "test"):
    d = json.load(open(f"meme_search/raw/meme-cap/data/memes-{s}.json"))
    print(s, "annotations:", len(d))            # 5823 and 559
print("LaMa MB:", os.path.getsize("meme_search/models/big-lama.pt") // 1_000_000)
```

If `images` is not 6416, the unzip was interrupted or the wrong zip was attached.
Do not continue until it is correct.

### Fast path: restore your old results

```python
# Only for the fast path. Dataset name: meme-search-results
!unzip -q -o /kaggle/input/meme-search-results/meme_search_results.zip -d .
```

---

## Step 3 — remove text (the slow step)

This runs **one process per GPU**. Two shards is the safe default on 16 GB T4s.

> **Important:** `--n 0` means all images. The old script defaulted to
> `--n 20`, which is why a previous run stopped after 20 images. If you already
> have 20 cleaned, that is fine: rerunning with `--n 0` resumes and keeps them.

Create the script:

```python
%%writefile run_remove.sh
#!/bin/bash
set -e
cd /kaggle/working/computer_vision_recipes
export TOKENIZERS_PARALLELISM=false

# FULL PATH: clean everything (resume-safe)
# FAST PATH: change --split all to --split test (only the 559 test images)
SPLIT=all

CUDA_VISIBLE_DEVICES=0 python meme_search/remove_text.py --n 0 --split $SPLIT --shard 0/2 --bs 8 --out meme_search/out > shard0.log 2>&1 &
P0=$!
CUDA_VISIBLE_DEVICES=1 python meme_search/remove_text.py --n 0 --split $SPLIT --shard 1/2 --bs 8 --out meme_search/out > shard1.log 2>&1 &
P1=$!
wait $P0 $P1
echo "ALL DONE"
```

Run it in the foreground so the cell waits for both shards:

```python
!bash run_remove.sh
```

If you only have one GPU, use `--shard 0/1` and remove `CUDA_VISIBLE_DEVICES=1`.
If you have lots of time and want more speed, run 4 shards with
`GPU_MEM_FRAC=0.45` and two processes per GPU; if you see CUDA OOM, go back to 2.

**Resume:** if the session dies, rerun `!bash run_remove.sh`. It skips images
that already have both `out/clean/<stem>.png` and `out/layout/<stem>.json`.

---

## Step 4 — verify the clean set (do not skip)

```python
import os, json
clean  = {os.path.splitext(f)[0] for f in os.listdir("meme_search/out/clean")}
layout = {os.path.splitext(f)[0] for f in os.listdir("meme_search/out/layout")}
test   = json.load(open("meme_search/raw/meme-cap/data/memes-test.json"))
test_stems = {os.path.splitext(m["img_fname"])[0] for m in test}

print("clean:", len(clean), "layout:", len(layout))
print("test covered:", len(clean & test_stems), "/", len(test_stems))
assert len(clean & test_stems) == len(test_stems), "test split is not fully cleaned"
print("OK: training will evaluate on the real test split")
```

Full path: `clean` should be 6,416. Fast path: 1,231 + 559 = 1,790.
The assert is the important part: without 559/559, `train_clip.py` now stops
instead of silently reporting trainval numbers.

---

## Step 5 — topic labels (needed for the video's topic rerank)

```python
!python meme_search/make_labels.py --model "ViT-B-16:openai" --bs 64
```

Writes `meme_search/labels/labels.csv`, `labels.json`, `memes_full.json`.
`search.py` and `write_jokes.py` read `memes_full.json` and add a topic score
on top of the CLIP score (the video's 70% → 80% top-3 rerank). Skip this only if
you do not want topic rerank; search still works with `--topic-weight 0`.

---

## Step 6 — fine-tune CLIP

```python
!python meme_search/train_clip.py \
  --model "ViT-B-16:openai" \
  --epochs 10 \
  --bs 128 \
  --lr 1e-5 \
  --clean-dir meme_search/out/clean \
  --out meme_search/runs/clip_b16
```

- T4 uses fp16 AMP + GradScaler (fixed in the repo); A100/L4 use bf16.
- Fast path (731 train images): use `--bs 64 --lr 5e-6` so you get ~11 steps/epoch.
- If you get CUDA OOM: `--bs 64 --lr 5e-6`.
- It prints `train=… val=… test=…` and refuses to run if the test split is not clean.
- Checkpoint: `meme_search/runs/clip_b16/best.pt` (best val meaning R@10).
- `results.json` is written after every epoch, so a crash does not lose the log.
- To score an existing checkpoint on the honest test split without training:
  `python meme_search/train_clip.py --eval-only --ckpt <path-to-best.pt>`.

Expected on the full data: val meaning R@10 around 34–36; literal R@10 around 90+.
On the fast path (731 train images) expect lower, but the test number is now honest.

---

## Step 7 — test the CLI search

No API key needed (keyword fill):

```python
!python meme_search/search.py "my code finally compiled after 6 hours of debugging" \
  --ckpt meme_search/runs/clip_b16/best.pt -k 3
```

`search.py` adds the topic rerank when `labels/memes_full.json` exists. To see
the difference, run once with `--topic-weight 0` and once with the default
`0.35`; keep whichever gives better top-3 hits on your agent queries.

With a **free** OpenRouter vision model (no paid access needed):

```python
import os
os.environ["OPENROUTER_API_KEY"] = "sk-or-v1-..."   # https://openrouter.ai/keys
```

```python
!python meme_search/search.py "when the bug is in production but you're on vacation" \
  --ckpt meme_search/runs/clip_b16/best.pt \
  --llm "google/gemma-4-26b-a4b-it:free" -k 3
```

Free vision models that currently work on OpenRouter:

- `google/gemma-4-26b-a4b-it:free` (default)
- `google/gemma-4-31b-it:free`
- `nvidia/nemotron-3.5-super-vl:free`

Free models are rate-limited (roughly 20 requests/min, 50/day). The code retries
429/5xx and falls back to keywords, so the demo never hard-fails. For a batch of
100 images, use the FiftyOne labeler below; it appends to a JSONL and resumes.

Note: `!export OPENROUTER_API_KEY=...` does **not** persist between notebook
cells. Use `os.environ[...] = ...` in a Python cell, as above.

---

## Step 8 — write jokes (the final pipeline step)

`search.py` only pre-fills slots with the query/keywords. `write_jokes.py`
does what the video shows: it gives the VLM the query, the agent's tone/moods/
topics, one role per text box, and the template image, then renders the answer.

```python
!python meme_search/write_jokes.py "when the bug is in production but you're on vacation" \
  --ckpt meme_search/runs/clip_b16/best.pt \
  --llm "google/gemma-4-26b-a4b-it:free" -k 3
```

Outputs `meme_search/out/jokes/<rank>_<template>.png` and `.json`.
Without `OPENROUTER_API_KEY`, or when the free model is rate-limited, it falls
back to the keyword fill so you still get a rendered meme.

Optional quality pass (the video's "what I'd do next"): generate 5 candidates
per query and ask a judge model to score them. This is deliberately not wired
in by default because free-tier limits make it slow; the structured prompt is
already the biggest win.

---

## Step 9 — export the browser demo

```python
!python meme_search/web/export_web.py --ckpt meme_search/runs/clip_b16/best.pt
```

This writes:

- `web/models/meme-clip/` — tokenizer + fp32 ONNX + real fp16 ONNX + int8 ONNX
- `web/data/embeddings.bin` — one 512-d vector per template
- `web/data/templates.json` — thumbnail size + text-slot boxes
- `web/data/templates/*.webp` — text-free thumbnails

Package only what the demo needs:

```python
!cd meme_search/web && zip -qr /kaggle/working/web_demo.zip \
  index.html app.js site.css serve.py site.json \
  models/meme-clip data
```

Download `web_demo.zip` from the Kaggle output panel.

---

## Step 10 — optional: 100-template FiftyOne subset

Requires the labels from Step 5.

```python
# make_voxel51_subset.py reads labels/ and out/ relative to meme_search/
!cd meme_search && python make_voxel51_subset.py --n 100 --split test
!cd meme_search && zip -qr /kaggle/working/voxel51_100.zip voxel51_100
```

Download `voxel51_100.zip`. It contains the images, `metadata.csv`,
`text_slots.coco.json`, and is small enough for an 8 GB Mac.

---

## Run the browser demo on your Mac

```bash
cd meme_search/web
unzip ~/Downloads/web_demo.zip -d .
python3 -m http.server 8000
# open http://127.0.0.1:8000
```

The page downloads the fp16 text encoder once (~120 MB), then searches entirely
in the tab. No server, no API key. The **AI fill** button only works if you serve
with `serve.py` and a key:

```bash
# from meme_search/web; use the repo venv so torch/open_clip are available
OPENROUTER_API_KEY=sk-or-v1-... ../../.venv/bin/python serve.py
```

(Without a key, multi-box templates use keyword fill; the static server is fine.)

---

## FiftyOne / Voxel51 — it is free

The paid product is **FiftyOne Teams/Cloud** (that is where the business email
comes in). The open-source `fiftyone` Python package is free, Apache-2.0, and
needs **no Voxel51 account**.

On your Mac:

```bash
python3 -m venv .venv-fiftyone
source .venv-fiftyone/bin/activate
pip install fiftyone

cd meme_search
unzip ~/Downloads/voxel51_100.zip -d .
python fiftyone_meme.py --build
python fiftyone_meme.py --launch
```

Optional agent labels (free OpenRouter vision model):

```bash
export OPENROUTER_API_KEY=sk-or-v1-...
export VLM=google/gemma-4-26b-a4b-it:free
python fiftyone_meme.py --label --limit 6   # inspect first
python fiftyone_meme.py --label             # resumes, appends to JSONL
```

Optional CLIP/UMAP brain and retrieval eval (needs the checkpoint locally):

```bash
python fiftyone_meme.py --brain
python fiftyone_meme.py --eval --ckpt runs/clip_b16/best.pt
```

If FiftyOne feels heavy on an 8 GB Air, skip it: the project does not need it.
`labels/labels.csv` and the browser demo are enough. Use the Kaggle subset if you
only want to browse.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `raw/memes` has < 6416 files | Re-unzip `memes.zip`; check the Kaggle dataset path. |
| `No cleaned test images` | Run `remove_text.py --n 0 --split test ...` (or `--split all`). |
| Only 20 images cleaned | You used the old default `--n 20`. Use `--n 0`; reruns resume and keep the 20. |
| CUDA OOM in `remove_text.py` | `--bs 4`, 2 shards, or `GPU_MEM_FRAC=0.45`. |
| Florence-2 OOM | Keep `Florence-2-base`; lower `--bs`. Do **not** switch to TrOCR — it has a different API. |
| LaMa slow | It runs on CPU by design; 512 px canvas is expected. |
| OpenRouter 429 | The code retries; use `google/gemma-4-31b-it:free` or wait. Keyword fallback always works. |
| Kaggle session timeout | Rerun the same cell; `remove_text.py` resumes. |
| `QuickGELU mismatch` warning | Harmless; keep the same `--model` string for train/search/export. |
| `weights_only` warning on `torch.load` | Harmless. |
| Web demo 404 on `text_model_fp16.onnx` | Re-run `export_web.py` (it now writes a real fp16 ONNX). |
| `'generator' object does not support the context manager protocol` | Latest FiftyOne returns a generator from `iter_samples`; pull the updated `fiftyone_meme.py` (or patch the two `with ... as it:` lines). |

---

## What changed in the repo for this run

- `train_clip.py`
  - Correct fp16 AMP + GradScaler on T4 (was bf16 autocast in eval and an unused scaler).
  - **No silent trainval fallback**: stops if the 559 test images are not cleaned.
  - Prints train/val/test counts; configurable `--num-workers`.
- `remove_text.py`
  - `--split {all,trainval,test}` so you can clean only the test split for a fast run.
  - `--ocr-model`, `--lama`, `--device` overrides.
  - Resume now requires both `clean/` and `layout/` files.
- `export_web.py`
  - Writes the `text_model_fp16.onnx` that `app.js` actually requests.
- `search.py`
  - Free-model retry on 429/5xx; removed the paid/reasoning-only parameter.
- `make_voxel51_subset.py`
  - `--split` option, clear error when a split has no cleaned images.
- `web/app.js`
  - Optional **AI fill** button for multi-box templates (uses `serve.py` + key).
- `make_labels.py`
  - Defaults to ViT-B-16 to match training and avoid a 1.7 GB ViT-L download.
