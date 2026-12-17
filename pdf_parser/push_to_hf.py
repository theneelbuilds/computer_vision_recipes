"""Push a trained layout detector (+ metrics model card) to the Hugging Face Hub.

  export HF_TOKEN=hf_xxx
  python push_to_hf.py --weights runs/y11s_full/weights/best.pt --repo <user>/doclaynet-yolo11s
  python push_to_hf.py --weights runs/y11s_full/weights/best.pt --repo <user>/doclaynet-yolo11s --onnx

On Kaggle put the token in Add-ons -> Secrets as HF_TOKEN, then:
  from kaggle_secrets import UserSecretsClient
  os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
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
ap.add_argument("--weights", required=True)
ap.add_argument("--repo", required=True, help="hf repo id, e.g. user/doclaynet-yolo11s")
ap.add_argument("--base", default="yolo11s.pt")
ap.add_argument("--dataset", default="docling-project/DocLayNet-v1.2")
ap.add_argument("--metrics", default=str(HERE / "results/eval.json"))
ap.add_argument("--onnx", action="store_true", help="also export best.onnx (imgsz 1024)")
ap.add_argument("--private", action="store_true")
ap.add_argument("--token", default=os.environ.get("HF_TOKEN"))
a = ap.parse_args()

api = HfApi(token=a.token)
api.create_repo(a.repo, repo_type="model", private=a.private, exist_ok=True)

# ---- card
metrics_md = ""
ej = Path(a.metrics)
if ej.exists():
    res = json.loads(ej.read_text())
    key = next((k for k in res if Path(k).name == Path(a.weights).name), None) or next(
        (k for k in res if Path(k).parent.parent.name == Path(a.weights).parent.parent.name), None
    )
    if key:
        r = res[key]
        metrics_md = (
            f"DocLayNet test subset: **mAP50-95 {r['mAP50-95']:.3f}**, mAP50 {r['mAP50']:.3f}\n\n"
            "| Class | mAP50-95 |\n|---|---|\n"
            + "\n".join(f"| {c} | {v:.3f} |" for c, v in r["per_class_mAP50-95"].items())
            + "\n"
        )

card = f"""---
license: agpl-3.0
library_name: ultralytics
pipeline_tag: object-detection
datasets:
  - {a.dataset}
tags:
  - yolo11
  - doclaynet
  - document-layout-analysis
  - pdf
---

# DocLayNet layout detector ({Path(a.weights).parent.parent.name})

Ultralytics YOLO11 fine-tuned on DocLayNet v1.2 for document page layout detection (11 classes).

{metrics_md}
## Classes
{", ".join(f"{i}: {c}" for i, c in enumerate(CLASSES))}

## Usage

```python
from ultralytics import YOLO

model = YOLO("best.pt")  # or hf_hub_download("{a.repo}", "best.pt")
results = model.predict("page.png", imgsz=1024, conf=0.25)
```

With the full `pdf_parser` pipeline:

```bash
hf download {a.repo} best.pt --local-dir models/doclaynet
python pdf_parser/parse_pdf.py file.pdf --weights models/doclaynet/best.pt
```

## Training
Fine-tuned from `{a.base}` with `pdf_parser/train.py` on DocLayNet v1.2 converted to YOLO format
(Ultralytics YOLO license: AGPL-3.0).
"""
Path("README_hf.md").write_text(card)
api.upload_file(path_or_fileobj="README_hf.md", path_in_repo="README.md", repo_id=a.repo, repo_type="model")
Path("README_hf.md").unlink()

api.upload_file(path_or_fileobj=a.weights, path_in_repo="best.pt", repo_id=a.repo, repo_type="model")
Path("classes.json").write_text(json.dumps(CLASSES))
api.upload_file(path_or_fileobj="classes.json", path_in_repo="classes.json", repo_id=a.repo, repo_type="model")
Path("classes.json").unlink()
if ej.exists():
    api.upload_file(path_or_fileobj=str(ej), path_in_repo="eval.json", repo_id=a.repo, repo_type="model")
    if (ej.parent / "eval.md").exists():
        api.upload_file(path_or_fileobj=str(ej.parent / "eval.md"), path_in_repo="eval.md", repo_id=a.repo, repo_type="model")

if a.onnx:
    from ultralytics import YOLO

    out = YOLO(a.weights).export(format="onnx", imgsz=1024, opset=17, simplify=True)
    api.upload_file(path_or_fileobj=str(out), path_in_repo="best.onnx", repo_id=a.repo, repo_type="model")
    print("uploaded onnx", out)

print("pushed -> https://huggingface.co/" + a.repo)
