"""Push the Lightroom world model (VQ-VAE + RoPE transformer + browser ONNX files) to the HF Hub.

  export HF_TOKEN=hf_xxx
  python push_to_hf.py --repo <user>/lightroom-world-model

Uploads only the final artifacts (about 99 MB):
  vqvae.pt         VQ-VAE tokenizer, 16x16 grid, K=512 (11 MB)
  world_model.pt   final RoPE world model, step 10000, 9.7M params (39 MB, no optimizer state)
  world_model.onnx / decoder.onnx  browser demo export (39 MB + 6 MB)
  rooms.json       starting rooms for the browser demo
  dream_step_10000.mp4  final rollout preview
Intermediate checkpoints, optimizer state and training caches stay local.
"""

import argparse
import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

HERE = Path(__file__).resolve().parent

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True, help="hf repo id, e.g. user/lightroom-world-model")
ap.add_argument("--vqvae", default=str(HERE / "runs/vqvae_ft/vqvae.pt"))
ap.add_argument(
    "--wm",
    default=str(HERE / "runs/rope1/ckpts/wm_010000.pt"),
    help="final checkpoint (the lean ckpts/ file: model + args, no optimizer state)",
)
ap.add_argument(
    "--onnx-dir",
    default=str(HERE / "web"),
    help="folder with world_model.onnx, decoder.onnx and rooms.json (from web/export_onnx.py)",
)
ap.add_argument(
    "--media",
    default=str(HERE / "runs/rope1/progress/step_010000.mp4"),
    help="optional rollout preview video",
)
ap.add_argument("--no-onnx", action="store_true")
ap.add_argument("--no-media", action="store_true")
ap.add_argument("--private", action="store_true")
ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--token", default=os.environ.get("HF_TOKEN"))
a = ap.parse_args()

vqvae, wm = Path(a.vqvae), Path(a.wm)
onnx_dir = Path(a.onnx_dir)
for p in (vqvae, wm):
    if not p.exists():
        raise SystemExit(f"missing {p}")
if ".ckpts/" not in str(wm) and wm.name == "world_model.pt":
    print("note: uploading an optimizer-state checkpoint; prefer runs/rope1/ckpts/wm_010000.pt")

CARD = f"""---
license: apache-2.0
tags:
  - world-model
  - vq-vae
  - transformer
  - rope
  - game-engine
  - onnx
---

# Lightroom world model (FireflyRoom)

A 9.7M-parameter Genie-style world model of a tiny 2D room: boxes, a flashlight you drive,
and fireflies that wander on their own. Given the past frames and your key press it predicts
the next frame, so you can play inside the dream.

```
real room -> frames + actions -> VQ-VAE -> 16x16 tokens -> world model -> next frame tokens -> VQ-VAE decoder -> pixels
```

- **VQ-VAE**: 64x64 RGB frame <-> 16x16 grid of codebook ids (K = 512). Trained with L1 + edge loss
  (no GAN), fireflies weighted 20x.
- **Dynamics**: 6-block spatio-temporal transformer, d = 256, 8 heads. Each block does spatial
  attention inside a frame, then causal temporal attention across frames.
- **Positions**: 3D RoPE over (row, column, time). Context frames at offsets
  `32, 16, 8, 4, 3, 2, 1, 0` plus an anchor frame (the first real frame). The next 256-token grid
  is predicted in one MaskGIT-style pass.
- **Actions**: `0` stay, `1` forward, `2` backward, `3` turn left, `4` turn right, `5` no action
  between two context frames.
- **Data**: 4,000 recorded episodes x 256 steps of `FireflyRoom` at 64x64 (~1M frames).
- **Training**: 2x T4 on Kaggle. Stage 1 (`dyn_k4`) learned from its own predictions for 12,000
  steps, then stage 2 (this RoPE model) for 10,000 steps, warm-started from stage 1.

## Files

| File | Size | What |
|---|---|---|
| `vqvae.pt` | 11 MB | VQ-VAE tokenizer (encoder + codebook + decoder) |
| `world_model.pt` | 39 MB | final RoPE world model, step 10,000 (`model`, `args`, `step`) |
| `world_model.onnx` | 39 MB | one transformer step (1-pass greedy) for the browser demo |
| `decoder.onnx` | 6 MB | VQ-VAE decoder, 256 token ids -> 64x64 RGBA |
| `rooms.json` | 79 KB | 8 starting rooms (8 real frames each, tokenized) |
| `dream_step_10000.mp4` | 3 MB | real room vs. dream rollout at the final step |

## Play locally

```bash
git clone https://github.com/theneelbuilds/computer_vision_recipes
cd computer_vision_recipes/world_model/lightroom

pip install torch numpy pillow pygame-ce rotary-embedding-torch
hf download {a.repo} vqvae.pt world_model.pt --local-dir runs/release

# full-screen dreamed UI: 16x16 id grid, memory strip, controller (arrows move, space re-syncs)
python play_live.py --vqvae runs/release/vqvae.pt --wm runs/release/world_model.pt

# real room and dream side by side, same key presses
python play_dream.py --vqvae runs/release/vqvae.pt --wm runs/release/world_model.pt
```

Install `ffmpeg` if you want to record MP4s from the demos (`c` key).

```python
from huggingface_hub import hf_hub_download

vq_path = hf_hub_download("{a.repo}", "vqvae.pt")
wm_path = hf_hub_download("{a.repo}", "world_model.pt")
# dream.load(vq_path, wm_path) -> (vq, wm), then dream.Dream(vq, wm, frames, actions)
```

## Browser demo (ONNX)

`world_model.onnx` runs one step: inputs `ctx` int64 `[1, 7, 256]`, `fa` int64 `[1, 8]`,
`times` float32 `[1, 8]`, `anchor` int64 `[1, 256]`, `anchor_time` float32 `[1]`; output `next`
int64 `[1, 256]` (greedy argmax, same as `DreamRoPE.step`). `decoder.onnx` takes `ids` int64
`[1, 256]` and returns `rgba` uint8 `[1, 64, 64, 4]`. Offset and action constants are in
`web/app.js`; the exact replay loop is mirrored in `web/export_onnx.py`.

## Evaluation

Dream error vs. the real room on held-out scenes (mean abs pixel error, 0-255; lower is better;
1-pass argmax decoding, no re-sync after the start):

| Dream steps | frozen last frame | world model |
|---|---|---|
| 1-10 | 15.9 | **6.5** |
| 11-30 | 44.2 | **20.7** |
| 31+ | 54.4 | **33.2** |

12 held-out scenes, 60 steps each, 1-pass argmax, no re-sync after the start
(`python eval_decoding.py --wm runs/rope1/world_model.pt --scenes 12 --steps 60 --fast`).

The dream stays sharp for a few seconds and then slowly drifts; press space (or New room) to
re-sync from real frames.

## Limitations

- Toy 2D 64x64 room only (`FireflyRoom`), 5 actions, 12 fps.
- Rollouts accumulate errors; long dreams can drift or melt.
- The `world_model.pt` checkpoint has the VQ-VAE and dynamics trained separately, so the
  tokenizer's reconstruction ceiling applies to everything the model dreams.
"""


def stage(folder: Path):
    shutil.copy2(vqvae, folder / "vqvae.pt")
    shutil.copy2(wm, folder / "world_model.pt")
    files = ["vqvae.pt", "world_model.pt"]
    if not a.no_onnx:
        for name in ("world_model.onnx", "decoder.onnx", "rooms.json"):
            src = onnx_dir / name
            if src.exists():
                shutil.copy2(src, folder / name)
                files.append(name)
            else:
                print("skip missing", src)
    if not a.no_media:
        media = Path(a.media)
        if media.exists():
            shutil.copy2(media, folder / "dream_step_10000.mp4")
            files.append("dream_step_10000.mp4")
        else:
            print("skip missing", media)
    return files


with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    files = stage(folder)
    (folder / "README.md").write_text(CARD)
    files.append("README.md")
    total = sum((folder / f).stat().st_size for f in files)
    print("staged:", ", ".join(files), f"({total / 1e6:.1f} MB)")
    if a.dry_run:
        print(CARD)
        raise SystemExit(0)
    api = HfApi(token=a.token)
    api.create_repo(a.repo, repo_type="model", private=a.private, exist_ok=True)
    api.upload_folder(
        folder_path=str(folder),
        repo_id=a.repo,
        repo_type="model",
        commit_message="Add Lightroom world model (VQ-VAE + RoPE transformer + ONNX)",
    )
    print("uploaded:", ", ".join(files))
print("pushed -> https://huggingface.co/" + a.repo)
