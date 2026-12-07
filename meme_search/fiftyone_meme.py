# fiftyone_meme.py
"""
python fiftyone_meme.py --build                  # load voxel51_100 into FiftyOne (+ metadata.csv fields)
python fiftyone_meme.py --label --limit 6        # test the VLM labeler on 6 images, inspect, then run without --limit
python fiftyone_meme.py --brain                  # CLIP embeddings, UMAP map, text-search index
python fiftyone_meme.py --eval --ckpt runs/clip_b16/best.pt   # zero-shot vs fine-tuned, top-1 / top-3 hit
python fiftyone_meme.py --launch
Env: OPENROUTER_API_KEY, VLM=<free vision model id, ends with :free>
(default VLM: google/gemma-4-26b-a4b-it:free)
"""

import argparse
import base64
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

import fiftyone as fo
import fiftyone.brain as fob

NAME = "meme_templates"
ROOT = Path("voxel51_100")
LABELS = ROOT / "agent_labels.jsonl"

PROMPT = """This is a blank meme template (its original text was removed). It has {n} text box(es).
Return ONLY valid JSON, no markdown:
{{"moods": [3-5 short moods this meme expresses],
  "topics": [3-5 topics/situations where it can be used],
  "search_queries": [4 different realistic user messages describing a situation this meme fits],
  "text_slots": [{{"slot": 1, "position": "top/middle/bottom...", "role": "what this box says in this meme format", "max_words": 8}}],
  "tone": "e.g. sarcastic, wholesome, deadpan"}}"""


def get_ds():
    return fo.load_dataset(NAME)


def build():
    if fo.dataset_exists(NAME):
        fo.delete_dataset(NAME)
    ds = fo.Dataset.from_dir(
        dataset_type=fo.types.COCODetectionDataset,
        data_path=str(ROOT / "images"),
        labels_path=str(ROOT / "text_slots.coco.json"),
        label_types="detections",
        label_field="text_slots",
        name=NAME,
    )
    meta = {r["filepath"]: r for r in csv.DictReader(open(ROOT / "metadata.csv"))}
    # Newer FiftyOne returns a generator (the old context-manager form broke
    # on Kaggle's Python 3.13 / latest FiftyOne).
    for s in ds.iter_samples(autosave=True):
        r = meta.get(Path(s.filepath).name)
        if not r:
            continue
        s["topic"] = fo.Classification(label=r["topic"])
        s["title"] = r["title"]
        s["original_text"] = r["original_text"]
        s["memecap_img_caption"] = r["memecap_img_caption"]
        s["memecap_meme_caption"] = r["memecap_meme_caption"]
        s.tags.append(r["topic"])
    ds.persistent = True
    print(ds)


def call_vlm(client, model, path, n_slots, tries=4):
    b64 = base64.b64encode(Path(path).read_bytes()).decode()
    mime = "image/png" if str(path).lower().endswith(".png") else "image/jpeg"

    for t in range(tries):
        try:
            r = client.chat.completions.create(
                model=model,
                max_tokens=3000,  # reasoning models spend part of this on hidden reasoning
                temperature=0.2,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": PROMPT.format(n=n_slots)},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:{mime};base64,{b64}"},
                            },
                        ],
                    }
                ],
            )

        except Exception as e:
            msg = str(e)
            print(f"  API retry {t + 1}: {type(e).__name__}: {msg[:200]}", file=sys.stderr)
            if "free-models-per-day" in msg:
                print("OpenRouter free daily quota exhausted; stopping.", file=sys.stderr)
                return None
            if t < tries - 1:
                time.sleep(20 * (t + 1))
            continue

        txt = r.choices[0].message.content

        if not txt:
            print("  Empty response from model; retrying.", file=sys.stderr)
            if t < tries - 1:
                time.sleep(15 * (t + 1))
            continue

        # Extract JSON safely, including responses wrapped in markdown.
        try:
            decoder = json.JSONDecoder()

            for i, char in enumerate(txt):
                if char == "{":
                    try:
                        data, _ = decoder.raw_decode(txt[i:])
                        if isinstance(data, dict):
                            return data
                    except json.JSONDecodeError:
                        continue

            print(
                f"  Invalid/truncated JSON response: {txt[:500]}",
                file=sys.stderr,
            )
            if t < tries - 1:
                time.sleep(15 * (t + 1))
            continue

        except Exception as e:
            print(f"  JSON parsing error: {e}", file=sys.stderr)
            if t < tries - 1:
                time.sleep(15 * (t + 1))
            continue

    return None


def label(limit):
    from openai import OpenAI

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ["OPENROUTER_API_KEY"],
    )
    model = os.environ.get("VLM", "google/gemma-4-26b-a4b-it:free")
    ds = get_ds()
    done = {}
    if LABELS.exists():
        for l in LABELS.open():
            d = json.loads(l)
            done[d["file"]] = d
    todo = [s for s in ds if Path(s.filepath).name not in done]
    if limit:
        todo = todo[:limit]
    with LABELS.open("a") as f:
        for s in todo:
            name = Path(s.filepath).name
            out = call_vlm(client, model, s.filepath, len(s.text_slots.detections))
            if out:
                f.write(json.dumps({"file": name, **out}) + "\n")
                f.flush()
                done[name] = {"file": name, **out}
                print("ok", name)
            time.sleep(4)  # stay under per-minute limits
    for s in ds.iter_samples(autosave=True):  # write results into the dataset
        d = done.get(Path(s.filepath).name)
        if d:
            s["agent_moods"] = d.get("moods", [])
            s["agent_topics"] = d.get("topics", [])
            s["agent_queries"] = d.get("search_queries", [])
            s["agent_slots"] = json.dumps(d.get("text_slots", []))
            s["agent_tone"] = d.get("tone", "")
    print(f"{len(done)} labeled")


def brain():
    ds = get_ds()
    fob.compute_visualization(
        ds, model="clip-vit-base32-torch", brain_key="clip_viz", method="umap"
    )
    fob.compute_similarity(
        ds, model="clip-vit-base32-torch", brain_key="clip_sim"
    )  # enables text search in the app


def evaluate(ckpt, spec):
    import open_clip
    import torch
    import torch.nn.functional as F
    from PIL import Image

    ds = get_ds().exists("agent_queries")
    files = [s.filepath for s in ds]
    qs, owner = [], []
    for i, s in enumerate(ds):
        for q in s["agent_queries"]:
            qs.append(q)
            owner.append(i)
    owner = torch.tensor(owner)
    name, pt = spec.split(":")
    dev = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    @torch.no_grad()
    def run(ck):
        model, _, pre = open_clip.create_model_and_transforms(name, pretrained=pt)
        if ck:
            model.load_state_dict(torch.load(ck, map_location="cpu"))
        model = model.to(dev).eval()
        tok = open_clip.get_tokenizer(name)
        im = torch.cat(
            [
                model.encode_image(
                    torch.stack(
                        [pre(Image.open(p).convert("RGB")) for p in files[i : i + 32]]
                    ).to(dev)
                )
                .float()
                .cpu()
                for i in range(0, len(files), 32)
            ]
        )
        tx = torch.cat(
            [
                model.encode_text(tok(qs[i : i + 64]).to(dev)).float().cpu()
                for i in range(0, len(qs), 64)
            ]
        )
        sims = F.normalize(tx, dim=-1) @ F.normalize(im, dim=-1).T
        rank = (sims > sims[torch.arange(len(owner)), owner][:, None]).sum(1) + 1
        return (rank <= 1).float().mean().item() * 100, (
            rank <= 3
        ).float().mean().item() * 100

    print(f"{len(files)} templates, {len(qs)} queries")
    for tag, ck in [("zero-shot", None), ("fine-tuned", ckpt)]:
        if tag == "fine-tuned" and not ck:
            continue
        t1, t3 = run(ck)
        print(f"{tag:11s} top-1 {t1:.1f}%  top-3 {t3:.1f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for a in ("build", "label", "brain", "eval", "launch"):
        ap.add_argument(f"--{a}", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument(
        "--model", default="ViT-B-16:openai"
    )  # must match what train_clip.py trained
    a = ap.parse_args()
    if a.build:
        build()
    if a.label:
        label(a.limit)
    if a.brain:
        brain()
    if a.eval:
        evaluate(a.ckpt, a.model)
    if a.launch:
        fo.launch_app(get_ds()).wait()
