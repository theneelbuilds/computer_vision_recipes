"""Fine-tune a COCO-pretrained YOLO11 on our DocLayNet YOLO-format slice.

Mac (MPS):
  python train.py --model yolo11s.pt --epochs 12 --imgsz 1024 --batch 8 --name y11s_doclaynet

Kaggle 2x T4 (DDP):
  python train.py --model yolo11s.pt --epochs 5 --imgsz 1024 --batch 16 --device 0,1 --workers 4 --name y11s_full

Resume after a session timeout (same --project/--name):
  python train.py --name y11s_full --resume
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

HERE = Path(__file__).resolve().parent

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="yolo11s.pt", help="pretrained checkpoint or .yaml")
ap.add_argument("--data", default=str(HERE / "data/doclaynet/data.yaml"))
ap.add_argument("--epochs", type=int, default=12)
ap.add_argument("--imgsz", type=int, default=1024)
ap.add_argument("--batch", type=int, default=8, help="total batch; split across GPUs with --device 0,1")
ap.add_argument("--device", default=None, help="None=auto, 0, 0,1, mps, cpu")
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--fraction", type=float, default=1.0)
ap.add_argument("--patience", type=int, default=50)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--lr0", type=float, default=None, help="initial LR (default: ultralytics auto)")
ap.add_argument("--cache", action="store_true")
ap.add_argument("--save-period", type=int, default=1, help="checkpoint every N epochs")
ap.add_argument("--project", default=str(HERE / "runs"))
ap.add_argument("--name", default="y11s_doclaynet")
ap.add_argument("--resume", nargs="?", const=True, default=False, help="resume from last.pt (or pass a checkpoint)")
a = ap.parse_args()

if a.resume:
    ckpt = a.resume if isinstance(a.resume, str) else str(Path(a.project) / a.name / "weights" / "last.pt")
    print("resuming", ckpt, flush=True)
    YOLO(ckpt).train(resume=True, device=a.device)
    raise SystemExit

kw = dict(
    data=a.data,
    epochs=a.epochs,
    imgsz=a.imgsz,
    batch=a.batch,
    fraction=a.fraction,
    device=a.device,
    workers=a.workers,
    seed=a.seed,
    project=a.project,
    name=a.name,
    exist_ok=True,
    save_period=a.save_period,
    cache=a.cache,
    patience=a.patience,
    # Documents are not natural images: no flips (text direction matters), no mosaic-heavy tricks at the end
    fliplr=0.0,
    flipud=0.0,
    mosaic=1.0,
    close_mosaic=3,
    hsv_h=0.0,
    hsv_s=0.2,
    hsv_v=0.3,
    degrees=0.0,
    scale=0.25,
    translate=0.05,
    cos_lr=True,
    plots=True,
    val=True,
)
if a.lr0 is not None:
    kw["lr0"] = a.lr0

YOLO(a.model).train(**kw)
