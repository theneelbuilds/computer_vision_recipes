"""Push a D-FINE layout checkpoint + ONNX export + metrics model card to the HF Hub.

  export HF_TOKEN=hf_xxx
  python push_dfine_to_hf.py --weights runs/dfine_nano/final --repo <user>/doclaynet-dfine-nano
"""

import argparse
import json
import os
from pathlib import Path

from huggingface_hub import HfApi

HERE = Path(__file__).resolve().parent
CLASSES = [
    "Caption",
    "Footnote",
    "Formula",
    "List-item",
    "Page-footer",
    "Page-header",
    "Picture",
    "Section-header",
    "Table",
    "Text",
    "Title",
]

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default=str(HERE / "runs/dfine_nano/final"))
ap.add_argument("--repo", required=True)
ap.add_argument("--onnx-dir", default=str(HERE / "web/models"))
ap.add_argument("--metrics", default=str(HERE / "results/dfine_eval.json"))
ap.add_argument("--base", default="ustc-community/dfine-nano-coco")
ap.add_argument("--dataset", default="docling-project/DocLayNet-v1.2")
ap.add_argument("--private", action="store_true")
ap.add_argument("--token", default=os.environ.get("HF_TOKEN"))
a = ap.parse_args()

api = HfApi(token=a.token)
api.create_repo(a.repo, repo_type="model", private=a.private, exist_ok=True)
api.upload_folder(folder_path=a.weights, repo_id=a.repo, repo_type="model")

metrics_md = ""
ej = Path(a.metrics)
if ej.exists():
    r = json.loads(ej.read_text())
    metrics_md = (
        f"DocLayNet test ({r.get('images', '?')} pages): "
        f"**mAP50-95 {r['mAP50-95']:.3f}**, mAP50 {r['mAP50']:.3f}\n\n"
        "| Class | mAP50-95 |\n|---|---|\n"
        + "\n".join(f"| {c} | {v:.3f} |" for c, v in r["per_class_mAP50-95"].items())
        + "\n"
    )
    api.upload_file(path_or_fileobj=str(ej), path_in_repo="dfine_eval.json", repo_id=a.repo, repo_type="model")
    if (ej.parent / "dfine_eval.md").exists():
        api.upload_file(
            path_or_fileobj=str(ej.parent / "dfine_eval.md"),
            path_in_repo="dfine_eval.md",
            repo_id=a.repo,
            repo_type="model",
        )

card = f"""---
license: apache-2.0
library_name: transformers
pipeline_tag: object-detection
base_model: {a.base}
datasets:
  - {a.dataset}
tags:
  - d-fine
  - doclaynet
  - document-layout-analysis
  - onnx
---

# D-FINE nano — DocLayNet layout detector

Fine-tuned from `{a.base}` (3.7M params) on DocLayNet v1.2 for the in-browser PDF
layout demo. Input is 1024x1024 RGB in 0-1 (no normalisation), so the same
checkpoint exports to `layout_fp16.onnx` (8 MB, WebGPU/WASM) with
`pdf_parser/web/export_onnx.py`.

{metrics_md}
## Classes
{", ".join(f"{i}: {c}" for i, c in enumerate(CLASSES))}

## Usage

```python
from transformers import DFineForObjectDetection

model = DFineForObjectDetection.from_pretrained("{a.repo}")
```

```python
# local ONNX check (repo root)
# python pdf_parser/web/check_onnx.py --weights <this repo> layout_fp16.onnx
```
"""
Path("README_dfine.md").write_text(card)
api.upload_file(path_or_fileobj="README_dfine.md", path_in_repo="README.md", repo_id=a.repo, repo_type="model")
Path("README_dfine.md").unlink()

for name in ("classes.json", "layout_fp16.onnx", "layout_fp32.onnx"):
    p = Path(a.onnx_dir) / name
    if p.exists():
        api.upload_file(path_or_fileobj=str(p), path_in_repo=name, repo_id=a.repo, repo_type="model")
        print("uploaded", name, round(p.stat().st_size / 1e6, 1), "MB")

print("pushed -> https://huggingface.co/" + a.repo)
