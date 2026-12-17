"""Evaluate a Hugging Face D-FINE layout checkpoint on the DocLayNet test split (COCO mAP).

  python evaluate_dfine.py --weights runs/dfine_nano/final --limit 500
  python evaluate_dfine.py --weights runs/dfine_nano/final
Writes results/dfine_eval.json and results/dfine_eval.md.
"""

import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from transformers import DFineForObjectDetection

from train_dfine import CLASSES, data_root, split_files

HERE = Path(__file__).resolve().parent

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True, help="local dir or HF repo id of DFineForObjectDetection")
ap.add_argument("--data", default=str(HERE / "data/doclaynet/data.yaml"))
ap.add_argument("--split", default="test")
ap.add_argument("--imgsz", type=int, default=1024)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--limit", type=int, default=0, help="max images (0 = all)")
ap.add_argument("--conf", type=float, default=0.01)
ap.add_argument("--topk", type=int, default=100)
ap.add_argument("--device", default=None)
ap.add_argument("--out", default=str(HERE / "results"))
a = ap.parse_args()

root = data_root(a.data)
files = split_files(root, a.split)
if a.limit:
    files = files[: a.limit]
files = [f for f in files if (root / "labels" / a.split / (f.stem + ".txt")).exists()]


# ---- ground truth in COCO format
images, annotations, ann_id = [], [], 1
meta = []
for i, f in enumerate(files, 1):
    with Image.open(f) as im:
        W, H = im.size
    images.append({"id": i, "width": W, "height": H, "file_name": f.name})
    meta.append((f, W, H))
    lp = root / "labels" / a.split / (f.stem + ".txt")
    for line in lp.read_text().splitlines():
        p = line.split()
        if len(p) != 5:
            continue
        c, cx, cy, w, h = int(float(p[0])), *map(float, p[1:])
        if w <= 0 or h <= 0 or not (0 <= c < len(CLASSES)):
            continue
        x, y = (cx - w / 2) * W, (cy - h / 2) * H
        bw, bh = w * W, h * H
        annotations.append(
            {"id": ann_id, "image_id": i, "category_id": c + 1,
             "bbox": [x, y, bw, bh], "area": bw * bh, "iscrowd": 0}
        )
        ann_id += 1
gt = {"images": images, "annotations": annotations,
      "categories": [{"id": i + 1, "name": c} for i, c in enumerate(CLASSES)]}
coco_gt = COCO()
with contextlib.redirect_stdout(io.StringIO()):
    coco_gt.dataset = gt
    coco_gt.createIndex()

# ---- predictions
if a.device:
    dev = torch.device(a.device)
else:
    dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
model = DFineForObjectDetection.from_pretrained(a.weights).eval().to(dev)
results = []
bs = a.batch
with torch.no_grad():
    for b0 in range(0, len(meta), bs):
        chunk = meta[b0 : b0 + bs]
        xs = []
        for f, W, H in chunk:
            im = Image.open(f).convert("RGB").resize((a.imgsz, a.imgsz), Image.BILINEAR)
            xs.append(torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1))
        x = torch.stack(xs).to(dev)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            out = model(pixel_values=x)
        logits = out.logits.float().cpu()
        boxes = out.pred_boxes.float().cpu()
        for j, (f, W, H) in enumerate(chunk):
            scores = torch.sigmoid(logits[j])  # [Q, C]
            flat = scores.flatten()
            k = min(a.topk, flat.numel())
            sc, idx = torch.topk(flat, k)
            cls = idx % len(CLASSES)
            qi = idx // len(CLASSES)
            b = boxes[j][qi]  # cx, cy, w, h in 0..1
            x0 = (b[:, 0] - b[:, 2] / 2) * W
            y0 = (b[:, 1] - b[:, 3] / 2) * H
            bw = b[:, 2] * W
            bh = b[:, 3] * H
            img_id = b0 + j + 1
            for s, c, x_, y_, w_, h_ in zip(sc.tolist(), cls.tolist(), x0.tolist(), y0.tolist(), bw.tolist(), bh.tolist()):
                if s < a.conf:
                    continue
                results.append(
                    {"image_id": img_id, "category_id": c + 1,
                     "bbox": [x_, y_, w_, h_], "score": s}
                )
print("images:", len(files), "predictions:", len(results), flush=True)

out_dir = Path(a.out)
out_dir.mkdir(parents=True, exist_ok=True)
if not results:
    raise SystemExit("no predictions above --conf")


def run_eval(cat_ids=None):
    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(results)
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        if cat_ids:
            ev.params.catIds = cat_ids
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return ev.stats


st = run_eval()
per = {}
for i, c in enumerate(CLASSES):
    s = run_eval([i + 1])
    per[c] = round(float(s[0]), 4)
res = {
    "weights": a.weights,
    "split": a.split,
    "images": len(files),
    "mAP50-95": round(float(st[0]), 4),
    "mAP50": round(float(st[1]), 4),
    "mAP75": round(float(st[2]), 4),
    "per_class_mAP50-95": per,
}
json.dump(res, open(out_dir / "dfine_eval.json", "w"), indent=2)
lines = [
    "| Class | mAP50-95 |",
    "|---|---|",
    f"| **mAP50-95 (all)** | **{res['mAP50-95']:.3f}** |",
    f"| mAP50 (all) | {res['mAP50']:.3f} |",
] + [f"| {c} | {per[c]:.3f} |" for c in CLASSES]
(out_dir / "dfine_eval.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
