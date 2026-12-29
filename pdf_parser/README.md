# PDF → clean data

Layout detector (YOLO11) + reading order + Granite-Docling 258M VLM for tables, formulas and scanned pages → markdown + JSON + layout overlay.

## Run
```
.venv/bin/python parse_pdf.py file.pdf --weights models/baseline/yolov11s-doclaynet.pt [--pages 0,1] [--no-vlm]
.venv/bin/python make_demo.py --weights <w> --out <dir>    # 4-panel before/after images
.venv/bin/python evaluate.py <weights...>                  # results/eval.md
```

## Train (full runbook: [../PDF_PARSER_TRAIN.md](../PDF_PARSER_TRAIN.md))
```
python prepare_data.py [--full] [--out /kaggle/temp/doclaynet] [--repeat 3]
python train.py --model yolo11s.pt --epochs 5 --imgsz 1024 --batch 16 --device 0,1 --name y11s_full
python evaluate.py runs/y11s_full/weights/best.pt --device 0            # results/eval.md
python push_to_hf.py --weights runs/y11s_full/weights/best.pt --repo <user>/doclaynet-yolo11s

# browser model (D-FINE nano, 3.7M params) -> web/models/layout_fp16.onnx
torchrun --nproc_per_node=2 train_dfine.py --epochs 10 --bs 4 --name dfine_nano
python evaluate_dfine.py --weights runs/dfine_nano/final                # results/dfine_eval.md
python web/export_onnx.py --weights runs/dfine_nano/final --data data/doclaynet
python push_dfine_to_hf.py --weights runs/dfine_nano/final --repo <user>/doclaynet-dfine-nano
```

`samples/` is gitignored: `python make_samples.py` recreates the demo PDFs.

## Results (DocLayNet v1.2, 2,500-page held-out test split)

| Model | Train data | Epochs | mAP50-95 | mAP50 |
|---|---|---|---|---|
| **YOLO11s** (production detector) | 8.7k pages, 3× oversampling of hard classes | 8 | **0.649** | **0.824** |
| D-FINE nano (browser demo) | same subset | 10 (3 + 7) | 0.463 | 0.625 |
| Public baseline (hantian/yolo-doclaynet, YOLO11s) | full DocLayNet, ~69k pages | 80 | 0.744 | 0.906 |

Trained on 2×T4 (Kaggle) at 1024px, ~42 min for 8 epochs. Per-class mAP50-95 on the
same 2,500 test pages:

| Class | YOLO11s | D-FINE nano |
|---|---|---|
| Text | **0.798** | 0.703 |
| Table | **0.766** | 0.659 |
| List-item | **0.706** | 0.445 |
| Title | **0.669** | 0.337 |
| Page-header | **0.661** | 0.577 |
| Section-header | **0.646** | 0.496 |
| Page-footer | **0.621** | 0.589 |
| Caption | **0.588** | 0.281 |
| Formula | **0.575** | 0.399 |
| Picture | **0.566** | 0.415 |
| Footnote | **0.539** | 0.190 |
| **mAP50-95** | **0.649** | 0.463 |
| **mAP50** | **0.824** | 0.625 |

The YOLO gap to the baseline is mostly training data volume (8.7k vs 69k pages), not
architecture — the 1/8-data run reached 0.608 and 8.7k pages with hard-class oversampling
reached 0.649, still without saturating.

Weights:
- YOLO11s → [NeelContractor/doclaynet-yolo11s](https://huggingface.co/NeelContractor/doclaynet-yolo11s) (`best.pt` + `best.onnx`)
- D-FINE nano → [NeelContractor/doclaynet-dfine-nano](https://huggingface.co/NeelContractor/doclaynet-dfine-nano) (`layout_fp16.onnx`, 8 MB)

## Demos
4-panel before/after images (original page | detected layout | naive text dump | our
markdown), generated on MPS (~75 s/page with the VLM):

**Two-column page + table** — naive extraction dumps table cells one per line; ours emits a
markdown table and keeps the caption next to it:

![ResNet p5](demo_finetuned/resnet_2col_p5_before_after.png)

**Scanned page (no text layer)** — naive extraction returns nothing; the layout detector +
Granite-Docling OCR the page into structured markdown:

![Scanned ResNet p0](demo_finetuned/resnet_scanned_p0_before_after.png)

**Merged-cell table** (Attention paper, p8):

![Attention p8](demo_finetuned/attention_p8_before_after.png)

**Two-column title/abstract** (ResNet p0):

![ResNet p0](demo_finetuned/resnet_2col_p0_before_after.png)

## Browser demo (no server)
The D-FINE nano checkpoint exports to an 8 MB fp16 ONNX model (`web/models/layout_fp16.onnx`)
that runs layout detection entirely client-side (WebGPU, WASM fallback) on a PDF page
rendered in the browser. No upload, no GPU.

```
python web/serve.py 8000     # http://127.0.0.1:8000
```
Needs `web/models/classes.json` + `layout_fp16.onnx` (both on the D-FINE HF repo) and a PDF
at `web/samples/sample.pdf`.

## Known issues
- Merged table cells are flattened (OTSL lcel/ucel → empty cells).
- Some captions are detected as Text by our model.
- Reading order is a 2-column heuristic.
- Patents are absent from our train slice.
- Rare classes (Title, Footnote) are weak with the subset training data.
- D-FINE nano (0.463) is a 10-epoch demo checkpoint, not a competitive detector.

## Next
- Train longer or on more shards (title/picture gap).
- Use the baseline detector as the default in the pipeline.
- LoRA the VLM on table crops.
- Add Voxel51 later: embeddings of failures, auto-label checks.
