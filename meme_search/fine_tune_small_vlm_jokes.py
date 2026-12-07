"""Fine-tune a small VLM (Qwen2.5-VL-3B) to write meme jokes.
Builds (image, prompt) -> joke pairs from out/jokes/*.json + out/clean templates.
"""
import glob, json, os
from PIL import Image

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (AutoProcessor, AutoModelForImageTextToText,
                          Trainer, TrainingArguments)

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"

def build_pairs():
    pairs = []
    for jf in glob.glob(f"{ROOT}/out/jokes/*.json"):
        d = json.load(open(jf))
        stem = os.path.splitext(os.path.basename(jf))[0].split("_", 1)[-1]
        img_path = f"{ROOT}/out/clean/{stem}.png"
        if not os.path.exists(img_path):
            img_path = f"{ROOT}/out/layout/../clean/{d['template']}"
        prompt = f"Write a short meme caption for this template about: {d['query']}"
        for s in d["slots"]:
            pairs.append({"image": img_path, "prompt": prompt, "answer": s["joke"]})
    return pairs

def main():
    pairs = build_pairs()
    processor = AutoProcessor.from_pretrained(MODEL)
    model = AutoModelForImageTextToText.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="auto")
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
                               learning_rate=2e-4, bf16=True, logging_steps=10),
    )
    trainer.train()
    model.save_pretrained("joke-vlm")

if __name__ == "__main__":
    main()
