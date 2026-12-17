"""Download DocLayNet v1.2 shards from Hugging Face and convert them to YOLO format.

Shards in the HF repo are grouped by document category, so we take shards spread
across the whole range to cover all six categories. Each parquet is deleted after
conversion to keep disk usage low. Rerunning resumes (finished shards are skipped).

  python prepare_data.py                                    # 9 train shards (~9.6k pages)
  python prepare_data.py --full --quality 82                # all 72 train shards (~69k pages)
  python prepare_data.py --full --out /kaggle/temp/doclaynet
  python prepare_data.py --repeat-classes Footnote,Formula,Title,Table --repeat 3
"""

import argparse
import io
import json
import os
import random
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

REPO = "docling-project/DocLayNet-v1.2"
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
]  # DocLayNet ids 1..11
CLS = {n: i for i, n in enumerate(CLASSES)}
HARD = "Footnote,Formula,Title,Table"


def train_shards(n, total=72):
    n = max(1, min(n, total))
    if n == total:
        idx = range(total)
    elif n == 1:
        idx = [0]
    else:
        idx = sorted({round(i * (total - 1) / (n - 1)) for i in range(n)})
    return [f"data/train-{i:05d}-of-{total:05d}.parquet" for i in idx]


VAL_SHARDS = [f"data/validation-{i:05d}-of-00007.parquet" for i in (0, 3, 6)]
TEST_SHARDS = [f"data/test-{i:05d}-of-00006.parquet" for i in (0, 2, 4)]


def convert(split, shard, stride, a, out, raw):
    marker = out / ".done" / f"{split}_{Path(shard).stem}.json"
    if marker.exists():
        return json.loads(marker.read_text())

    path = hf_hub_download(REPO, shard, repo_type="dataset", local_dir=str(raw))
    pf = pq.ParquetFile(path)
    img_dir, lbl_dir = out / "images" / split, out / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    demo = a.demo_pdfs and split == "test"
    cols = ["image", "bboxes", "category_id", "metadata"] + (["pdf"] if demo else [])
    row, kept, cats = 0, 0, Counter()
    for rg in range(pf.num_row_groups):
        for r in pf.read_row_group(rg, columns=cols).to_pylist():
            row += 1
            if (row - 1) % stride:
                continue
            if a.limit and kept >= a.limit:
                break
            kept += 1
            m = r["metadata"]
            name = f"{m['doc_category']}_{m['page_hash'][:16]}"
            cats[m["doc_category"]] += 1
            img_path, lbl_path = img_dir / f"{name}.jpg", lbl_dir / f"{name}.txt"
            if img_path.exists() and lbl_path.exists():
                continue  # resume an interrupted shard
            img = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
            W, H = img.size
            img.save(img_path, quality=a.quality)
            lines = []
            for (x, y, w, h), c in zip(r["bboxes"], r["category_id"]):
                if w <= 0 or h <= 0:
                    continue
                cx, cy = (x + w / 2) / W, (y + h / 2) / H
                lines.append(
                    f"{c - 1} {min(max(cx, 0), 1):.6f} {min(max(cy, 0), 1):.6f} {min(w / W, 1):.6f} {min(h / H, 1):.6f}"
                )
            lbl_path.write_text("\n".join(lines))
            # keep a few original PDFs from the test split for the end-to-end demo
            if demo and r.get("pdf") and random.random() < 0.03:
                demo_dir = out / "demo_pdfs"
                demo_dir.mkdir(parents=True, exist_ok=True)
                (demo_dir / f"{name}.pdf").write_bytes(r["pdf"])
        if a.limit and kept >= a.limit:
            break
    os.remove(path)
    res = {"split": split, "shard": shard, "rows": row, "kept": kept, "categories": dict(cats)}
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(res))
    return res


def write_repeat_list(out, repeat, classes):
    """List every train image once, and images containing a hard class `repeat` times."""
    ids = {CLS[c] for c in classes}
    img_dir, lbl_dir = out / "images/train", out / "labels/train"
    lines, hard = [], 0
    for f in sorted(img_dir.glob("*.jpg")):
        lp = lbl_dir / f"{f.stem}.txt"
        is_hard = False
        if lp.exists():
            for line in lp.read_text().splitlines():
                if line and int(float(line.split()[0])) in ids:
                    is_hard = True
                    break
        rel = f"./{f.relative_to(out).as_posix()}"
        lines.append(rel)
        if is_hard:
            hard += 1
            lines.extend([rel] * (repeat - 1))
    (out / "train_repeat.txt").write_text("\n".join(lines) + "\n")
    return len(lines), hard


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "data/doclaynet"))
    ap.add_argument("--raw", default=str(HERE / "raw"))
    ap.add_argument("--shards", type=int, default=9, help="how many of the 72 train shards to use, spread evenly")
    ap.add_argument("--full", action="store_true", help="use all 72 train shards (~69k pages)")
    ap.add_argument("--train-stride", type=int, default=1, help="keep every Nth row per train shard")
    ap.add_argument("--val-stride", type=int, default=3, help="keep every Nth row per val shard")
    ap.add_argument("--quality", type=int, default=90, help="JPEG quality for saved page images")
    ap.add_argument("--limit", type=int, default=0, help="max pages per shard (smoke test)")
    ap.add_argument("--no-demo-pdfs", action="store_true")
    ap.add_argument("--repeat-classes", default=HARD, help="comma-separated hard classes to oversample in train")
    ap.add_argument("--repeat", type=int, default=0, help="total copies of hard-class images (0 = off, 3 = video)")
    a = ap.parse_args()
    a.demo_pdfs = not a.no_demo_pdfs
    random.seed(0)

    out = Path(a.out).resolve()
    raw = Path(a.raw).resolve()
    out.mkdir(parents=True, exist_ok=True)
    plan = {
        "train": (train_shards(72 if a.full else a.shards), a.train_stride),
        "val": (VAL_SHARDS, a.val_stride),
        "test": (TEST_SHARDS, 1),
    }

    # merge saved shard markers so a resumed run keeps the full stats
    stats = {"train": Counter(), "val": Counter(), "test": Counter()}
    for split, (shards, stride) in plan.items():
        for s in shards:
            marker = out / ".done" / f"{split}_{Path(s).stem}.json"
            if marker.exists():
                res = json.loads(marker.read_text())
                stats[split].update(res["categories"])
                print(split, s, "cached", res["kept"], flush=True)
                continue
            res = convert(split, s, stride, a, out, raw)
            stats[split].update(res["categories"])
            print(split, s, res["kept"], json.dumps(dict(stats[split])), flush=True)

    train_meta = "images/train"
    if a.repeat > 1:
        labels = [c.strip() for c in a.repeat_classes.split(",") if c.strip()]
        n_lines, n_hard = write_repeat_list(out, a.repeat, labels)
        train_meta = "train_repeat.txt"
        print(f"repeat: {n_hard} hard-class images -> {n_lines} train entries (x{a.repeat})", flush=True)

    (out / "data.yaml").write_text(
        f"path: {out}\ntrain: {train_meta}\nval: images/val\ntest: images/test\n"
        "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES))
    )
    json.dump({k: dict(v) for k, v in stats.items()}, open(out / "stats.json", "w"), indent=2)
    print("done", {k: sum(v.values()) for k, v in stats.items()}, "->", out, flush=True)


if __name__ == "__main__":
    main()
