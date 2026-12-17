# PDF parser — Kaggle / Colab runbook

Train the `pdf_parser/` layout detector on DocLayNet on a **free Kaggle GPU (T4 × 2)** or Colab,
evaluate it, run the demos, and push the final checkpoint to Hugging Face.

Two trained models are involved:

| | Track A — layout detector (CLI pipeline) | Track B — browser demo (optional) |
|---|---|---|
| Model | **YOLO11** (`train.py`, matches the README table) | **D-FINE nano** 3.7M params (`train_dfine.py`, the video's browser model) |
| Output | `best.pt` → `parse_pdf.py` / `make_demo.py` | `final/` → ONNX 8 MB → runs in the browser |
| Time on Kaggle T4×2 | fast subset ~2–3 h; full ~8–11 h | subset only (benchmark first) |

> The scripts in this repo previously hardcoded `device="mps"` and the 1/8 data slice.
> They now take `--device`, `--data`, `--out`, `--full`, oversampling and resume flags.

---

## Before Kaggle (on your Mac, once)

```bash
cd /Users/neelcontractor/Projects/computer-vision-recipes
git add pdf_parser PDF_PARSER_TRAIN.md KAGGLE_TRAIN.md
git commit -m "pdf_parser: runnable train/eval/push scripts + Kaggle/Colab runbook"
git push
```

1. Create a Hugging Face token with **Write** access: https://huggingface.co/settings/tokens
2. In Kaggle: **Add-ons → Secrets → Add secret**, name `HF_TOKEN`, paste the token.

---

## Step 0 — Kaggle notebook setup

1. kaggle.com → **Create → New Notebook**.
2. Right sidebar → **Settings**:
   - **Accelerator: GPU T4 x2**
   - **Internet: On**
   - Persistence: **Files only**
3. Check GPUs in the first cell:

```python
!nvidia-smi --query-gpu=name,memory.total --format=csv
!df -h /tmp /kaggle/working
```

You should see 2 × Tesla T4 (16 GB each). `/tmp` is the big scratch disk — put the dataset
there (full DocLayNet is ~15–25 GB of JPEGs; `/kaggle/working` only keeps ~20 GB of output).

---

## Step 1 — clone + install

```python
!git clone https://github.com/theneelbuilds/computer_vision_recipes.git || (cd computer_vision_recipes && git pull --ff-only)
%cd computer_vision_recipes/pdf_parser

# Do NOT reinstall torch: Kaggle's CUDA torch is preinstalled.
!pip install -q -U ultralytics transformers "huggingface_hub>=0.34" accelerate pyarrow pymupdf pycocotools
!pip install -q onnx onnxruntime onnxslim          # only needed for the browser export (Track B / --onnx)
```

Verify:

```python
import torch, ultralytics, transformers
print("torch", torch.__version__, "| GPUs:", torch.cuda.device_count(),
      "| ultralytics", ultralytics.__version__, "| transformers", transformers.__version__)
```

Expect `GPUs: 2` and `transformers >= 4.53` (`DFineForObjectDetection` must import).
If you are on Colab, prefix shell commands with `!` and use `/content/doclaynet` instead of `/tmp/doclaynet`.

---

## Step 2 — prepare DocLayNet (YOLO format)

Pick one profile:

| Command | Train pages | Use when |
|---|---|---|
| `--shards 9` (default) | ~9.6k (1/8) | quick run / benchmark (~3–4 GB on disk) |
| `--shards 36` | ~35k (half) | middle ground (~8–12 GB) |
| `--full` | **69,375** (all) | video v2 quality (full DocLayNet train) |

Always add `--repeat 3` to oversample the weak classes (`Footnote,Formula,Title,Table` 3×,
like the video). It writes `train_repeat.txt` and points `data.yaml` at it.

```python
# FAST (recommended first run)
!python prepare_data.py --out /tmp/doclaynet --raw /tmp/raw --quality 85 --repeat 3

# or FULL (all 72 shards, ~69k pages)
# !python prepare_data.py --out /tmp/doclaynet --raw /tmp/raw --full --quality 82 --repeat 3

# if disk/time is tight: every 2nd page of all 72 shards = ~35k pages
# !python prepare_data.py --out /tmp/doclaynet --raw /tmp/raw --full --train-stride 2 --quality 82 --repeat 3
```

It downloads shards one at a time from `docling-project/DocLayNet-v1.2`, converts to
`images/{train,val,test}` + `labels/...`, deletes each parquet, and is **resume-safe**
(finished shards are skipped, so rerunning continues where it stopped).

Verify before training:

```python
import json, glob, os
s = json.load(open("/tmp/doclaynet/stats.json"))
print("pages:", {k: sum(v.values()) for k, v in s.items()})
print("train jpg:", len(glob.glob("/tmp/doclaynet/images/train/*.jpg")),
      "labels:", len(glob.glob("/tmp/doclaynet/labels/train/*.txt")),
      "test jpg:", len(glob.glob("/tmp/doclaynet/images/test/*.jpg")))
print("train entries:", len(open("/tmp/doclaynet/train_repeat.txt").read().splitlines()))
print(open("/tmp/doclaynet/data.yaml").read())
```

Fast profile ≈ **8.6–9.6k train**, ≈ **930 val**, ≈ **2,500 test**. Full ≈ **69.4k train**.
`train entries` should be larger than `train jpg` (hard-class pages repeated).

> `data.yaml` stores the absolute `path: /tmp/doclaynet`. If `/tmp` is wiped (new Kaggle
> session), rerun Step 2 before training/eval — everything else can be resumed from the
> checkpoint you saved.

---

## Step 3 — fine-tune YOLO11 (Track A)

```python
# FAST: 9.6k pages, 8 epochs, 2x T4 (~2-3 h)
!python train.py --data /tmp/doclaynet/data.yaml --model yolo11s.pt \
  --epochs 8 --imgsz 1024 --batch 16 --device 0,1 --workers 4 --name y11s_fast

# FULL: 69k pages + 3x oversampling, 5 epochs, 2x T4 (start early, ~8-11 h)
# !python train.py --data /tmp/doclaynet/data.yaml --model yolo11s.pt \
#   --epochs 5 --imgsz 1024 --batch 16 --device 0,1 --workers 4 --name y11s_full
```

- `--batch 16` is the **total** batch (8 per T4). If you see CUDA OOM: `--batch 8`.
- The video's lightweight winner is `--model yolo11n.pt` (2.6M params, beat the 0.74
  baseline). Use it if you want a tiny model; `yolo11s.pt` matches the README table.
- Watch training live:

```python
!tail -n 5 runs/y11s_fast/results.csv
# or: %load_ext tensorboard; %tensorboard --logdir runs
```

- The best checkpoint is `runs/<name>/weights/best.pt`, last state `weights/last.pt`.
- `--save-period 1` (default) writes a checkpoint every epoch.
- **If the Kaggle session dies / hits 12 h** (re-run Step 2 first if `/tmp` is gone):

```python
!python train.py --name y11s_full --device 0,1 --resume
```

Expected: val mAP50-95 climbing every epoch (the 1/8-data Mac run in README reached
0.608 still rising; full data + oversampling should land higher, ~0.65–0.72).

---

## Step 4 — evaluate on the DocLayNet test split

```python
!python evaluate.py runs/y11s_fast/weights/best.pt --data /tmp/doclaynet/data.yaml --split test --device 0
!cat results/eval.md
```

Writes `results/eval.json` + `results/eval.md` (overall + per-class mAP) — this is the table
for the README and the HF model card.

---

## Step 5 — push the trained model to Hugging Face

```python
import os
from kaggle_secrets import UserSecretsClient
os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
```

```python
# creates the repo, uploads best.pt + classes.json + eval.json/md + a model card README
# add --onnx to also export/upload best.onnx (imgsz 1024)
!python push_to_hf.py --weights runs/y11s_fast/weights/best.pt \
  --repo <your-hf-user>/doclaynet-yolo11s --onnx
```

Verify locally / on the Hub:

```python
!hf auth whoami
!hf download <your-hf-user>/doclaynet-yolo11s best.pt --local-dir /tmp/check
```

Push **as soon as the model is evaluated**, before starting anything else — it is the
safest place for the checkpoint and the model card is generated from `results/eval.json`.

---

## Step 6 — demos + Granite-Docling VLM (CLI pipeline)

`samples/` is gitignored; recreate the demo PDFs, then download the VLM once:

```python
!mkdir -p samples
!python - <<'PY'
import urllib.request, fitz
urllib.request.urlretrieve("https://arxiv.org/pdf/1706.03762", "samples/attention.pdf")
urllib.request.urlretrieve("https://arxiv.org/pdf/1512.03385", "samples/resnet_2col.pdf")
# scanned copy of page 0 (image-only, no text layer) for the scanned-page demo
src = fitz.open("samples/resnet_2col.pdf"); p = src[0]
pix = p.get_pixmap(dpi=150)
out = fitz.open(); pg = out.new_page(width=p.rect.width, height=p.rect.height)
pg.insert_image(pg.rect, pixmap=pix); out.save("samples/resnet_scanned.pdf")
print("samples ready")
PY

!hf download ibm-granite/granite-docling-258M --local-dir models/granite-docling-258M
```

Run the pipeline on one page and the 4-panel before/after demo:

```python
!python parse_pdf.py samples/resnet_2col.pdf --weights runs/y11s_fast/weights/best.pt --pages 0 --out out/full
!python make_demo.py --weights runs/y11s_fast/weights/best.pt --out demo_finetuned
```

- `parse_pdf.py` uses CUDA fp16 for Granite-Docling now (was MPS/CPU only).
- Skip the VLM (fast, text-layer only): add `--no-vlm` to either command.
- Package what you want to keep and download from the Kaggle output panel:

```python
!zip -qr /kaggle/working/pdf_parser_demo.zip demo_finetuned results
```

(put copies of `demo_finetuned/` and `results/` in `/kaggle/working` if needed; the repo
folder is already under `/kaggle/working/computer_vision_recipes`.)

---

## Step 7 — Track B: D-FINE nano for the browser (optional)

The web app (`web/app.js`) expects the D-FINE ONNX export, so you need a D-FINE checkpoint
to finish the browser demo. `train_dfine.py` fine-tunes the Hugging Face D-FINE nano
checkpoint (`ustc-community/dfine-nano-coco`, 3.7M params, same 0–1 input as
`web/export_onnx.py`) on the exact same `/tmp/doclaynet` data.

**Benchmark first** — HF D-FINE is heavier per step than YOLO:

```python
# 1 epoch on 2,000 images to measure minutes/epoch on your GPUs
!python train_dfine.py --data /tmp/doclaynet/data.yaml --epochs 1 --bs 4 --limit 2000 --workers 4 --name dfine_bench
# checkpoints: runs/dfine_bench/checkpoint-*/ and runs/dfine_bench/final
```

Then train on a subset that fits your session (all 69k pages on T4s may be too slow; use
`--shards 36` or `--shards 18` in Step 2 into a separate `--out`, e.g. `/tmp/doclaynet-df`):

```python
# 2x T4 with DDP (4 per GPU x grad-accum 2 = effective batch 16)
!torchrun --nproc_per_node=2 train_dfine.py --data /tmp/doclaynet/data.yaml \
  --epochs 10 --bs 4 --grad-accum 2 --workers 4 --name dfine_nano

# single GPU (Colab): just python train_dfine.py ... --bs 4
# resume after timeout:
# !python train_dfine.py --data /tmp/doclaynet/data.yaml --name dfine_nano --resume
```

Evaluate (COCO mAP via pycocotools):

```python
!python evaluate_dfine.py --weights runs/dfine_nano/final --data /tmp/doclaynet/data.yaml --device cuda
!cat results/dfine_eval.md
```

Push to HF:

```python
!python - <<'PY'
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
repo = "<your-hf-user>/doclaynet-dfine-nano"
api.create_repo(repo, repo_type="model", exist_ok=True)
api.upload_folder(folder_path="runs/dfine_nano/final", repo_id=repo)
for f in ("results/dfine_eval.json", "results/dfine_eval.md"):
    api.upload_file(path_or_fileobj=f, path_in_repo=f.split("/")[-1], repo_id=repo)
print("pushed https://huggingface.co/" + repo)
PY
```

Export ONNX (8 MB fp16) and verify it matches PyTorch:

```python
!python web/export_onnx.py --weights runs/dfine_nano/final --data /tmp/doclaynet
!python web/check_onnx.py --weights runs/dfine_nano/final --data /tmp/doclaynet web/models/layout_fp16.onnx
```

Upload the exported ONNX so you can run the browser demo from your Mac:

```python
!python - <<'PY'
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
repo = "<your-hf-user>/doclaynet-dfine-nano"
for f in ("classes.json", "layout_fp32.onnx", "layout_fp16.onnx"):
    api.upload_file(path_or_fileobj=f"web/models/{f}", path_in_repo=f, repo_id=repo)
print("onnx pushed")
PY
```

---

## Back on your Mac — use the trained models

```bash
cd /Users/neelcontractor/Projects/computer-vision-recipes/pdf_parser
uv pip install --python ../.venv/bin/python ultralytics pymupdf huggingface_hub pyarrow   # once

hf download <your-hf-user>/doclaynet-yolo11s best.pt --local-dir models/doclaynet-yolo11s
hf download ibm-granite/granite-docling-258M --local-dir models/granite-docling-258M

../.venv/bin/python parse_pdf.py samples/resnet_2col.pdf --weights models/doclaynet-yolo11s/best.pt
```

Browser demo (needs the D-FINE ONNX from Step 7):

```bash
cd /Users/neelcontractor/Projects/computer-vision-recipes/pdf_parser
mkdir -p web/models web/samples
hf download <your-hf-user>/doclaynet-dfine-nano layout_fp16.onnx --local-dir web/models
hf download <your-hf-user>/doclaynet-dfine-nano classes.json --local-dir web/models
cp samples/resnet_2col.pdf web/samples/sample.pdf
../.venv/bin/python web/serve.py 8000        # open http://127.0.0.1:8000  (add ?wasm to force CPU)
```

`web/serve.py` maps `/r2/pdf-parser/*` to the `web/` folder so the static demo works
locally with no server or API key.

---

## Colab notes

- Same commands; replace `/tmp/` with `/content/` and drop `!` when using a code cell.
- Free Colab is **1 × T4** (`--device 0 --batch 8` for YOLO; plain `python train_dfine.py`).
- `/content` is wiped on disconnect. Save checkpoints to Drive or push to HF often; rerun
  Step 2 after a disconnect before `--resume`.
- Colab Pro L4/A100 (bf16) is the better fit for full 69k + D-FINE.

---

## Rough timeline (Kaggle T4 × 2, free 30 GPU-h/week)

| Stage | Fast (9 shards) | Full (72 shards) |
|---|---|---|
| clone + install | 2 min | 2 min |
| data prep | 10–20 min | 1–2 h |
| YOLO11 1024 px | 8 ep ≈ 2–3 h | 5 ep ≈ 8–11 h |
| eval + demo + push | 15–20 min | 15–20 min |
| D-FINE (benchmark first) | 2k-image bench ≈ 10–20 min | subset recommended |

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `prepare_data.py`: `KeyError: 'image'` | Fixed in repo (parquet column is `image`, not `images`). `git pull`. |
| `DataLabelError` / `No labels found` | Pass `--data /tmp/doclaynet/data.yaml`; `data.yaml` has an absolute `path:` — if `/tmp` was wiped rerun Step 2. |
| Disk full during data prep | Use `--shards 36`, `--train-stride 2`, or `--quality 78`; data must go in `/tmp`, not `/kaggle/working`. |
| CUDA OOM in YOLO | `--batch 8` (or 4), keep `--device 0,1`. |
| CUDA OOM in D-FINE | `--bs 2 --grad-accum 4`, or use a GPU with more VRAM (Colab L4/A100). |
| `Using MPS` / device error | No longer hardcoded; pass `--device 0` or `--device 0,1` (auto-detects on Mac). |
| `DFineForObjectDetection` import error | `pip install -U transformers` (needs ≥ 4.53). |
| `requires accelerate>=1.1.0` | Included in Step 1 (`pip install accelerate`). |
| `pycocotools` missing in `evaluate_dfine.py` | `pip install pycocotools`. |
| Kaggle session timeout at 12 h | Checkpoints every epoch; rerun Step 2 if `/tmp` is gone, then `--resume`. Prefer the fast/full-div2 profile for a single session. |
| `504`/slow HF downloads | Retry; `prepare_data.py` resumes per shard. Internet must be ON. |
| `make_demo.py`: missing sample PDFs | Run the sample-creation snippet in Step 6 (`samples/` is gitignored). |
| Granite-Docling OOM / dtype error | Script picks CUDA fp16 now; on old `transformers` upgrade it. Try `--no-vlm` to verify layout only. |
| `export_onnx.py`: `No module named onnxslim` | `pip install onnxslim onnx onnxruntime`. |
| HF `401` / `403` when pushing | Token needs **Write** role; check `hf auth whoami`; on Kaggle use the Secrets cell. |
| D-FINE loss still ~40–50 after 1 epoch | Normal early (denoising + aux losses); watch `loss_vfl/loss_bbox/loss_giou` drop over several epochs. |
| `train_dfine.py` eval at 128 px fails (`topk out of range`) | Use 1024 (default); tiny sizes have fewer than 300 encoder queries. |
| D-FINE training checkpoint path | `runs/dfine_nano/final` is what `evaluate_dfine.py`, `export_onnx.py`, `check_onnx.py` and the HF push use. |
