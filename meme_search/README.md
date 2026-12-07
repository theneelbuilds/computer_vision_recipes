# Meme search

Type a situation, get a blank meme template back with the text slots pre-filled.

```
query ──CLIP──> best text-free template ──> slots (from OCR boxes) ──> pre-filled, editable meme
```

## Pipeline

| Step | Script | What it does |
|---|---|---|
| 0 | `baseline.py` | Zero-shot CLIP retrieval on the original MemeCap memes |
| 1 | `remove_text.py` | Florence-2 OCR (text + boxes) → mask → LaMa inpaint. Writes `out/clean/` (templates) and `out/layout/` (text boxes, font size, colors) |
| 2 | `train_clip.py` | Fine-tune CLIP on clean template ↔ MemeCap captions; evaluates text→meme retrieval |
| 3 | `search.py` | Query → top-k templates (CLIP + optional topic rerank), groups OCR lines into slots, pre-fills them (full query in the main slot, most important words found by CLIP leave-one-out in the others) |
| 4 | `write_jokes.py` | Same retrieval, then asks a VLM to write one line per slot using the agent's moods/topics/slot roles, and renders the finished meme |
| — | `make_labels.py` | Zero-shot topic labels + metadata export (CSV / FiftyOne JSON); powers the topic rerank |

Data: [MemeCap](https://github.com/eujhwang/meme-cap) in `raw/` (6,416 images; 5,823 trainval, 559 test).
LaMa weights: `models/big-lama.pt` from `huggingface.co/fashn-ai/LaMa`.

The finished Kaggle artifacts are public on Hugging Face:

```bash
# checkpoint + full labels
hf download NeelContractor/meme-search-clip --include "clip_b16.zip" --local-dir .
unzip -o clip_b16.zip -d meme_search

# full 6,416 cleaned templates and layouts (about 4.9 GB)
hf download NeelContractor/meme-search-clip --include "out/clean/*" --local-dir meme_search
hf download NeelContractor/meme-search-clip --include "out/layout.zip" --local-dir .
unzip -o out/layout.zip -d meme_search
```

```bash
python remove_text.py --n 0 --shard 0/2 --bs 8   # one process per GPU; resume-safe
python make_labels.py --model ViT-B-16:openai     # topic labels for the rerank
python train_clip.py --epochs 10 --bs 128 --lr 1e-5 --out runs/clip_b16
python search.py "my code finally compiled after 6 hours of debugging" --ckpt runs/clip_b16/best.pt
python write_jokes.py "my code finally compiled after 6 hours of debugging" --ckpt runs/clip_b16/best.pt
```

`search.py` adds a topic score on top of the CLIP score when
`labels/memes_full.json` exists (the video's 70% → 80% top-3 rerank).
`--topic-weight 0` disables it.

`write_jokes.py` is the final pipeline step: the VLM prompt contains the user
query, the agent's tone/moods/topics, and one role per text box, then the answer
is drawn back into the template at the OCR boxes. Without an API key it falls
back to the keyword fill.

`remove_text.py` is resume-safe. For a quick run, `--split test` cleans only the
559 test images; `train_clip.py` now refuses to report "test" numbers unless the
whole test split is cleaned (no silent trainval fallback).

## Browser demo (transformers.js)

```bash
python web/export_web.py                       # fine-tuned text encoder -> ONNX, template embeddings, slots, thumbnails
python web/serve.py                            # then open http://127.0.0.1:8000
```
Text filling: one text box gets the full query, shortened (stopwords, then least CLIP-important words dropped) if it doesn't fit;
templates with several boxes get one line per box from a free OpenRouter vision model
(`google/gemma-4-26b-a4b-it:free` by default) when you click **AI fill**. `serve.py` makes that call so the
`OPENROUTER_API_KEY` never reaches the page; without a key (or on a static server) it falls back to keywords.
Only the CLIP text encoder runs in the browser (121 MB fp16 ONNX; the int8 version is 61 MB but drifts to
cosine ~0.96, so the demo uses fp16). Template image embeddings are precomputed. Search ~0.2 s, including
leave-one-out word importance.

## Results (ViT-B-16, 559 test memes, text→image Recall@10)

Numbers below are from a full run on all 6,416 images. A run on a subset (e.g.
1,231 cleaned images) will be lower, and is only comparable if the 559 test
images are cleaned too.

| | meaning | title | literal |
|---|---|---|---|
| Zero-shot, original memes (text visible) | 80.3 | 36.9 | 62.9 |
| Zero-shot, text removed | 25.2 | 17.0 | 80.5 |
| Fine-tuned, text removed (best val epoch = 3) | **34.8** | 17.5 | **93.2** |

- Most of the zero-shot "meaning" score came from CLIP reading the printed text: removing it drops R@10 from 80 to 25.
- Removing the text *helps* literal (visual) queries: 63 → 80 zero-shot.
- Fine-tuning recovers part of the meaning gap (25 → 35) and pushes literal retrieval to 93. It overfits after ~3 epochs (5.3k training images); checkpoint is picked on a 500-meme val split.
- Ceiling: many MemeCap meaning captions describe the specific joke that was in the (now removed) text, so they cannot be fully recovered from pixels.
