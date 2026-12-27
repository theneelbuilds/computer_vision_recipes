# World model: a playable dream of a room

A tiny room with boxes, a flashlight you drive, and fireflies that fly around on their own.
We record it, then train a model to *dream* it: given the last few frames and your key press,
it generates the next frame. After a short warm-up from real frames, every pixel you see is generated.

```
real room ──record──> frames + actions ──VQ-VAE──> 16x16 tokens ──world model──> next frame tokens ──decode──> pixels
```

## Pipeline

| Step | Script | What it does |
|---|---|---|
| Environment | `env.py` | `FireflyRoom`: 2–3 fixed boxes, a flashlight cone (tank controls), 1–2 fireflies that wander and bounce off walls. 2D ray casting for shadows |
| 1. Record | `record.py`, `record_all.sh` | A scripted player drives the flashlight; saves frames (64x64) + actions per episode |
| 2. Pack | `pack.py` | Packs episodes into memory-mapped arrays in `cache/` |
| 3. Tokenizer | `vqvae.py` | VQ-VAE: 64x64 frame ↔ 16x16 grid of codebook ids (K=512). Pixel + edge losses, fireflies weighted extra |
| 4. Tokenize | `tokenize_frames.py` | Encodes every frame once; the world model only ever sees integers |
| 5. World model | `dynamics_rope.py`, `train_rope.py` | Genie-style transformer: spatial + temporal attention, 3D RoPE, causal in time, MaskGIT prediction of the next frame (final model, 9.8M params) |
| 6. Play | `play_live.py`, `play_dream.py`, `dream.py` | Drive the flashlight inside the dream, live or side by side with the real room |

`dynamics.py` / `train_dynamics.py` are the first version (learned position embeddings, 4-frame context), kept for comparison.

## Pretrained weights

Final checkpoints are on Hugging Face: [`NeelContractor/lightroom-world-model`](https://huggingface.co/NeelContractor/lightroom-world-model)
(`vqvae.pt` 11 MB + `world_model.pt` 39 MB, plus `world_model.onnx` / `decoder.onnx` for the browser demo).

Install dependencies from the repo root with `uv sync` (or `pip install torch numpy pillow pygame-ce rotary-embedding-torch`).
`ffmpeg` is only needed for recording MP4s.

```bash
cd world_model/lightroom

# Download the released weights
hf download NeelContractor/lightroom-world-model vqvae.pt world_model.pt --local-dir runs/release
python play_live.py --vqvae runs/release/vqvae.pt --wm runs/release/world_model.pt
python play_dream.py --vqvae runs/release/vqvae.pt --wm runs/release/world_model.pt
```

Or play from the Kaggle outputs. The unzipped `wm_final.zip` lives at
`computer_vision_recipes/world_model/lightroom/runs/`; point the scripts at it with a symlink:

```bash
cd world_model/lightroom
ln -sfn ../../computer_vision_recipes/world_model/lightroom/runs runs

python play_live.py                       # defaults: runs/vqvae_ft/vqvae.pt + runs/rope1/world_model.pt
python play_dream.py                      # real room vs. dream side by side
python dream.py rollout --wm runs/rope1/world_model.pt --steps 200 --episodes 3
python eval_decoding.py --wm runs/rope1/world_model.pt --scenes 12 --steps 60 --fast
```

12-scene held-out dream error (mean abs pixel error, 0-255; 1-pass argmax):

| Dream steps | frozen last frame | world model |
|---|---|---|
| 1-10 | 15.9 | **6.5** |
| 11-30 | 44.2 | **20.7** |
| 31+ | 54.4 | **33.2** |

Push the final artifacts (weights, ONNX export, preview, model card) to the Hub with:

```bash
HF_TOKEN=hf_xxx python push_to_hf.py --repo <user>/lightroom-world-model
```

`web/export_onnx.py` re-exports `web/world_model.onnx` + `web/decoder.onnx` + `web/rooms.json`
from the local checkpoints. It expects the two final files at fixed names:

```bash
mkdir -p video_assets/checkpoints
ln -sf "$PWD/runs/vqvae_ft/vqvae.pt" video_assets/checkpoints/vqvae_FINAL_16x16_K512.pt
ln -sf "$PWD/runs/rope1/ckpts/wm_010000.pt" video_assets/checkpoints/world_model_FINAL_rope1_step10000_9.8M.pt
python web/export_onnx.py
```

## Quick start

```bash
# 1. record + pack (256-step episodes for the RoPE model)
python record.py --episodes 4000 --steps 256 --out data_long
python pack.py --data data_long --out cache_long

# 2. tokenizer, then tokenize
python vqvae.py --out runs/vqvae_ft --gan_start 999999 --fly_w 20
python tokenize_frames.py --cache cache_long --vqvae runs/vqvae_ft/vqvae.pt

# 3. world model
python train_rope.py --cache cache_long --d 256 --layers 6 --batch 64 --steps 10000 --out runs/rope1
# (the released model was warm-started from a first-version run with --init)

# 4. play inside the dream (defaults: runs/vqvae_ft/vqvae.pt, runs/rope1/world_model.pt)
python play_live.py
python play_dream.py     # real room vs. dream, same key presses
```

`record_all.sh` runs recording in 8 parallel workers; `train_vq*.sh` / `train_wm*.sh` are the shell recipes used for the earlier runs.

Keys in the dream: arrows drive the flashlight, `space` re-syncs from a real frame, `n` new room, `c` records an MP4, `q` quits.

## What mattered

- **No GAN in the tokenizer.** It went unstable; plain L1 + edge loss with fireflies weighted 20x kept them sharp.
- **Train on its own mistakes.** Pure teacher forcing made dreams melt after a few frames; feeding back the model's own predictions (plus token noise) during training fixed the drift.
- **3D RoPE + dense recent frames.** Rotary positions over (row, col, time) were the biggest win; spreading the context over older frames did not help.
- **1-pass decoding** beat multi-pass MaskGIT refinement for rollout quality.

Other tools: `eval_decoding.py` / `eval_onestep.py` (dream error vs. the real room), `progress.py` + `make_progress_video.py` ("watch it learn" videos), `render_showcase*.py` (the showcase videos).
