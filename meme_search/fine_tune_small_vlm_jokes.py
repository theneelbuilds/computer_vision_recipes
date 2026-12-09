"""Fine-tune a small VLM (Qwen2.5-VL-3B) to write meme jokes."""
import glob, json, os
from PIL import Image

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (AutoProcessor, AutoModelForImageTextToText,
                          Trainer, TrainingArguments)

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"

def find_image(d, jf):
    cand = []
    if d.get("template"):
        cand += [os.path.join(ROOT, "out", "clean", d["template"]),
                 os.path.join(ROOT, "out", "clean", os.path.basename(d["template"]))]
    stem = os.path.splitext(os.path.basename(jf))[0].split("_", 1)[-1]
    for root, _, fs in os.walk(ROOT):
        for f in fs:
            if f.startswith(stem) and f.lower().endswith((".png", ".jpg", ".jpeg")):
                cand.append(os.path.join(root, f))
    for c in cand:
        if c and os.path.exists(c):
            return c
    return None

def build_pairs():
    pairs = []
    for jf in glob.glob(f"{ROOT}/**/*.json", recursive=True):
        try:
            d = json.load(open(jf))
        except Exception:
            continue
        if not isinstance(d, dict) or "slots" not in d or "query" not in d:
            continue
        img_path = find_image(d, jf)
        if img_path is None:
            continue
        prompt = f"Write a short meme caption for this template about: {d['query']}"
        for s in d["slots"]:
            if isinstance(s, dict) and "joke" in s:
                pairs.append({"image": img_path, "prompt": prompt, "answer": s["joke"]})
    print("pairs:", len(pairs))
    return pairs

def main():
    pairs = build_pairs()
    if not pairs:
        raise SystemExit("No training pairs found. Check dataset paths.")
    processor = AutoProcessor.from_pretrained(MODEL)
    from transformers import BitsAndBytesConfig
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForImageTextToText.from_pretrained(MODEL, quantization_config=bnb, device_map="auto")
    model.gradient_checkpointing_enable()
    lora = LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)

    def fmt(ex):
        img = Image.open(ex["image"]).convert("RGB")
        messages = [
            {"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": ex["prompt"]}]},
            {"role": "assistant", "content": [{"type": "text", "text": ex["answer"]}]},
        ]
        text = processor.apply_chat_template(messages, tokenize=False)
        inputs = processor(text=text, images=img, return_tensors="pt")
        inputs["labels"] = inputs["input_ids"].clone()
        return {k: v.squeeze(0) for k, v in inputs.items()}

    ds = Dataset.from_list(pairs).map(fmt, remove_columns=["image", "prompt", "answer"])
    trainer = Trainer(
        model=model,
        train_dataset=ds,
        args=TrainingArguments(output_dir="joke-vlm", num_train_epochs=3,
                               per_device_train_batch_size=1, gradient_accumulation_steps=8,
                               learning_rate=2e-4, fp16=True, logging_steps=10),
    )
    trainer.train()
    model.save_pretrained("joke-vlm")
    processor.save_pretrained("joke-vlm")

if __name__ == "__main__":
    main()
