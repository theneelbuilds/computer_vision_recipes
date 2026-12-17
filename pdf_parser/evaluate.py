"""Evaluate one or more layout models on the held-out DocLayNet test subset.

python evaluate.py runs/y11s_doclaynet/weights/best.pt models/baseline/yolov11s-doclaynet.pt
python evaluate.py runs/y11s_full/weights/best.pt --device 0 --split test
Writes results/eval.json and a markdown table to results/eval.md.
"""

import argparse
import json
from pathlib import Path

from ultralytics import YOLO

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
ap.add_argument("weights", nargs="+")
ap.add_argument("--data", default=str(HERE / "data/doclaynet/data.yaml"))
ap.add_argument("--split", default="test")
ap.add_argument("--imgsz", type=int, default=1024)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--device", default=None)
ap.add_argument("--out", default=str(HERE / "results"))
a = ap.parse_args()

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
res = {}
for w in a.weights:
    m = YOLO(w)
    r = m.val(
        data=a.data,
        split=a.split,
        imgsz=a.imgsz,
        batch=a.batch,
        device=a.device,
        plots=False,
        verbose=False,
        project=str(HERE / "runs/eval"),
        name=Path(w).stem,
        exist_ok=True,
    )
    per = {CLASSES[c]: round(float(r.box.maps[c]), 4) for c in range(len(CLASSES))}
    res[w] = {
        "mAP50-95": round(float(r.box.map), 4),
        "mAP50": round(float(r.box.map50), 4),
        "per_class_mAP50-95": per,
    }
    print(w, res[w]["mAP50-95"], res[w]["mAP50"], flush=True)
json.dump(res, open(out / "eval.json", "w"), indent=2)
names = list(res)


def label(n):
    if "runs/" in n:
        parts = Path(n).parts
        return parts[parts.index("runs") + 1]
    return Path(n).stem


lines = [
    "| Class | " + " | ".join(label(n) for n in names) + " |",
    "|---|" + "---|" * len(names),
]
lines.append(
    "| **mAP50-95 (all)** | "
    + " | ".join(f"**{res[n]['mAP50-95']:.3f}**" for n in names)
    + " |"
)
lines.append(
    "| mAP50 (all) | " + " | ".join(f"{res[n]['mAP50']:.3f}" for n in names) + " |"
)
for c in CLASSES:
    lines.append(
        f"| {c} | "
        + " | ".join(f"{res[n]['per_class_mAP50-95'][c]:.3f}" for n in names)
        + " |"
    )
(out / "eval.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
