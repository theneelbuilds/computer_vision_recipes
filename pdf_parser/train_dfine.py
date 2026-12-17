"""Fine-tune D-FINE (HF transformers implementation) on DocLayNet -> browser demo model.

Same 11 DocLayNet classes, 1024x1024 RGB in 0-1 with no normalisation, so the
checkpoint works with web/export_onnx.py and web/app.js.

Single GPU:
  python train_dfine.py --data data/doclaynet/data.yaml --epochs 10 --bs 4 --name dfine_nano

2x T4 (DDP, 4 per GPU):
  torchrun --nproc_per_node=2 train_dfine.py --data data/doclaynet/data.yaml --epochs 10 --bs 4 --name dfine_nano

Resume after a session timeout:
  python train_dfine.py --name dfine_nano --resume
"""

import argparse
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import DFineForObjectDetection, Trainer, TrainingArguments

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


def data_root(path):
    p = Path(path)
    if p.is_dir():
        return p.resolve()
    text = p.read_text()
    m = re.search(r"^path:\s*(.+)$", text, re.M)
    return Path(m.group(1).strip()).resolve() if m else (p.parent / "..").resolve()


def split_files(root, split):
    rep = root / "train_repeat.txt"
    if split == "train" and rep.exists():
        out = []
        for line in rep.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("./"):
                line = line[2:]
            out.append(root / line)
        return [f for f in out if f.exists()]
    return sorted((root / "images" / split).glob("*.jpg"))


class DocLayNet(Dataset):
    def __init__(self, root, split, size=1024, limit=0):
        self.root, self.split, self.size = Path(root), split, size
        files = split_files(root, split)
        self.files = []
        for f in files:
            lp = self.root / "labels" / split / (f.stem + ".txt")
            if lp.exists() and lp.read_text().strip():
                self.files.append(f)
            if limit and len(self.files) >= limit:
                break

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        f = self.files[i]
        img = Image.open(f).convert("RGB")
        labels, boxes = [], []
        lp = self.root / "labels" / self.split / (f.stem + ".txt")
        for line in lp.read_text().splitlines():
            p = line.split()
            if len(p) != 5:
                continue
            c, cx, cy, w, h = int(float(p[0])), *map(float, p[1:])
            if 0 <= c < len(CLASSES) and w > 0 and h > 0:
                labels.append(c)
                boxes.append([cx, cy, w, h])
        x = np.asarray(img.resize((self.size, self.size), Image.BILINEAR), dtype=np.float32) / 255.0
        return {
            "pixel_values": torch.from_numpy(x).permute(2, 0, 1),
            "labels": {
                "class_labels": torch.tensor(labels, dtype=torch.long),
                "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            },
        }


def collate(batch):
    return {
        "pixel_values": torch.stack([b["pixel_values"] for b in batch]),
        "labels": [b["labels"] for b in batch],
    }


class LossDictTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        outputs = model(**inputs)
        self._loss_dict = getattr(outputs, "loss_dict", None) or {}
        return (outputs.loss, outputs) if return_outputs else outputs.loss

    def log(self, logs, start_time=None):
        keep = ("loss_vfl", "loss_bbox", "loss_giou")
        if getattr(self, "_loss_dict", None):
            logs = {**logs, **{k: float(v.detach()) for k, v in self._loss_dict.items() if k in keep}}
        super().log(logs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ustc-community/dfine-nano-coco")
    ap.add_argument("--data", default=str(HERE / "data/doclaynet/data.yaml"))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=4, help="per-device batch size")
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="max train images (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="dfine_nano")
    ap.add_argument("--project", default=str(HERE / "runs"))
    ap.add_argument("--resume", nargs="?", const=True, default=None)
    ap.add_argument("--save-steps", type=int, default=0, help="also checkpoint every N steps")
    ap.add_argument("--no-amp", action="store_true")
    a = ap.parse_args()

    out = Path(a.project) / a.name
    out.mkdir(parents=True, exist_ok=True)
    root = data_root(a.data)
    train_ds = DocLayNet(root, "train", a.imgsz, a.limit)
    print("train images:", len(train_ds), "from", root, flush=True)

    id2label = {i: c for i, c in enumerate(CLASSES)}
    model = DFineForObjectDetection.from_pretrained(
        a.model,
        num_labels=len(CLASSES),
        id2label=id2label,
        label2id={c: i for i, c in id2label.items()},
        ignore_mismatched_sizes=True,
    )

    cuda = torch.cuda.is_available()
    bf16 = cuda and not a.no_amp and torch.cuda.is_bf16_supported()
    fp16 = cuda and not a.no_amp and not bf16
    targs = TrainingArguments(
        output_dir=str(out),
        per_device_train_batch_size=a.bs,
        gradient_accumulation_steps=a.grad_accum,
        num_train_epochs=a.epochs,
        learning_rate=a.lr,
        weight_decay=1e-4,
        lr_scheduler_type="cosine",
        warmup_steps=200,
        bf16=bf16,
        fp16=fp16,
        dataloader_num_workers=a.workers,
        dataloader_pin_memory=cuda,
        logging_steps=20,
        save_strategy="epoch",
        save_total_limit=2,
        save_steps=a.save_steps or 500_000,
        remove_unused_columns=False,
        report_to="none",
        ddp_find_unused_parameters=True,
        seed=a.seed,
        data_seed=a.seed,
    )
    trainer = LossDictTrainer(model=model, args=targs, train_dataset=train_ds, data_collator=collate)
    trainer.train(resume_from_checkpoint=a.resume)
    final = out / "final"
    trainer.save_model(str(final))
    print("saved", final, flush=True)


if __name__ == "__main__":
    main()
