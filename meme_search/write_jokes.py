"""Step 4: query -> template -> VLM-written joke, rendered into the text slots.

  python write_jokes.py "my code finally compiled after 6 hours" \
      --ckpt runs/clip_b16/best.pt -k 3

This is the final step from the video: use the enriched labels (moods, topics,
slot roles, tone) as instructions for a VLM, then put the answer back into the
template at the OCR boxes recorded by remove_text.py.

Outputs (default out/jokes/):
  <rank>_<template>.png    the finished meme
  <rank>_<template>.json   query, template, scores, slots, joke text, fill mode

Without OPENROUTER_API_KEY (or if the free model is rate-limited) it falls
back to the CLIP keyword fill, so the script still produces a usable meme.
"""

import argparse
import json
import os

from PIL import Image

from search import (
    LLM_MODEL,
    ROOT,
    Index,
    agent_meta,
    default_slot,
    fill_slots,
    group_slots,
    render,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("-k", type=int, default=3)
    ap.add_argument("--model", default="ViT-B-16:openai")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--llm", default=LLM_MODEL)
    ap.add_argument("--no-llm", action="store_true", help="skip the API and use CLIP keywords")
    ap.add_argument("--topic-weight", type=float, default=0.35)
    ap.add_argument("--agent-weight", type=float, default=0.25)
    ap.add_argument("--out", default=f"{ROOT}/out/jokes")
    args = ap.parse_args()

    idx = Index(
        args.model,
        args.ckpt,
        topic_weight=args.topic_weight,
        agent_weight=args.agent_weight,
    )
    os.makedirs(args.out, exist_ok=True)
    for r, (f, score) in enumerate(idx.search(args.query, args.k)):
        stem = os.path.splitext(f)[0]
        img = Image.open(f"{ROOT}/out/clean/{f}").convert("RGB")
        lay = json.load(open(f"{ROOT}/out/layout/{stem}.json"))
        slots = group_slots(lay["text"], img.height) or [default_slot(img)]
        imp = idx.word_importance(args.query, f)
        meta = agent_meta(f)
        texts, how = fill_slots(
            args.query, slots, imp, img, args.llm, meta=meta, use_llm=not args.no_llm
        )

        out_png = f"{args.out}/{r + 1}_{stem}.png"
        render(img, slots, texts).save(out_png)
        json.dump(
            {
                "query": args.query,
                "template": f,
                "score": round(score, 4),
                "topic_weight": args.topic_weight,
                "fill": how,
                "tone": meta.get("tone", ""),
                "moods": meta.get("moods", []),
                "topics": meta.get("topics", []),
                "slots": [
                    {
                        "bbox": s["bbox"],
                        "font_px": s["line_h"],
                        "color": s["color"],
                        "stroke": s["stroke"],
                        "lines": s["lines"],
                        "joke": t,
                    }
                    for s, t in zip(slots, texts)
                ],
            },
            open(f"{args.out}/{r + 1}_{stem}.json", "w"),
            indent=1,
        )
        print(f"{r + 1}. {out_png} score={score:.3f} [{how}] {texts}")


if __name__ == "__main__":
    main()
