Exact Commands for Kaggle/Colab
1. Create Kaggle Notebook → Settings: GPU T4 × 2, Internet: ON
2. Cell 1: Setup & Install
!git clone https://github.com/avbiswas/computer_vision_recipes.git
%cd computer_vision_recipes
!pip install -q open-clip-torch transformers pillow numpy matplotlib torch torchvision onnx onnxruntime huggingface_hub requests
3. Cell 2: Download Data (~500MB) + LaMa Model (~200MB)
!mkdir -p meme_search/raw meme_search/models

# MemeCap dataset
!cd meme_search/raw && git clone https://github.com/eujhwang/meme-cap.git 2>/dev/null || \
  wget -q https://github.com/eujhwang/meme-cap/archive/refs/heads/main.zip && unzip -q main.zip && mv meme-cap-main meme-cap

# LaMa TorchScript
!wget -q -O meme_search/models/big-lama.pt https://huggingface.co/fashn-ai/LaMa/resolve/main/big-lama.pt

# Verify
!ls meme_search/raw/memes/ | head -5
!ls meme_search/raw/meme-cap/data/
!ls meme_search/models/
4. Cell 3: Remove Text (Run 6 Cells in Parallel — one per shard)
# Cell 3a (Shard 0/6)
!python meme_search/remove_text.py --shard 0/6 --bs 8 --out meme_search/out &

# Cell 3b (Shard 1/6) — run in SEPARATE cell
!python meme_search/remove_text.py --shard 1/6 --bs 8 --out meme_search/out &

# Cell 3c (Shard 2/6)
!python meme_search/remove_text.py --shard 2/6 --bs 8 --out meme_search/out &

# Cell 3d (Shard 3/6)
!python meme_search/remove_text.py --shard 3/6 --bs 8 --out meme_search/out &

# Cell 3e (Shard 4/6)
!python meme_search/remove_text.py --shard 4/6 --bs 8 --out meme_search/out &

# Cell 3f (Shard 5/6)
!python meme_search/remove_text.py --shard 5/6 --bs 8 --out meme_search/out &
Wait for all 6 to finish (check !ls meme_search/out/clean | wc -l → should be ~6416)
5. Cell 4: Generate Labels (CPU, ~2 min)
!python meme_search/make_labels.py --model "ViT-B-16:openai" --bs 64
6. Cell 5: Fine-tune CLIP (~15-20 min on T4)
!python meme_search/train_clip.py \
  --model "ViT-B-16:openai" \
  --epochs 10 \
  --bs 128 \
  --lr 1e-5 \
  --clean-dir meme_search/out/clean \
  --out meme_search/runs/clip_b16
Watch for best: epoch X (typically epoch 3-4). Output: meme_search/runs/clip_b16/best.pt
7. Cell 6: Test Search
# Without OpenRouter key (keyword fallback)
!python meme_search/search.py "my code finally compiled after 6 hours of debugging" \
  --ckpt meme_search/runs/clip_b16/best.pt -k 3

# With free OpenRouter model (set key first)
!export OPENROUTER_API_KEY="sk-or-v1-..." && \
python meme_search/search.py "when the bug is in production but you're on vacation" \
  --ckpt meme_search/runs/clip_b16/best.pt \
  --llm "google/gemma-4-26b-a4b-it:free" -k 3
8. Cell 7: Export Web Demo (run once, then download web/ folder to run locally)
!pip install -q onnx onnxruntime
!python meme_search/web/export_web.py --ckpt meme_search/runs/clip_b16/best.pt
🖥️ Run Browser Demo Locally (on your MacBook)
# After downloading the `web/` folder from Kaggle
cd meme_search/web
python serve.py
# Open http://127.0.0.1:8000
🔧 If Florence-2 OOMs on T4 (16GB)
Edit meme_search/remove_text.py line 39:
# Change from:
name="florence-community/Florence-2-large"
# To smaller model:
name="microsoft/trocr-base-handwritten"  # or "florence-community/Florence-2-base"
And adjust batch size: --bs 4 instead of --bs 8.
✅ Quick Verify First (run before full pipeline)
# Test baseline works (runs on CPU/MPS in ~30 sec)
!python meme_search/baseline.py --models "ViT-B-16:openai"
