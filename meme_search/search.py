"""Query -> best meme templates with pre-filled, editable text slots.

  python search.py "my code finally compiled after 6 hours" --ckpt runs/clip/best.pt -k 3

1. CLIP ranks text-free templates (out/clean) against the query.
2. Text lines found by remove_text.py (out/layout) are grouped into slots.
3. Leave-one-out CLIP scoring finds the query words that drive the match; they pre-fill the slots.
   One box: the full query, shortened (least important words dropped) if it doesn't fit.
   Several boxes: a free OpenRouter vision model (default google/gemma-4-26b-a4b-it:free,
   needs OPENROUTER_API_KEY) sees the template and writes one line per box; falls back to keywords.
4. Writes out/search/<rank>_<name>.png (preview) and .json (slots, for an editor).
"""

import argparse
import json
import os
import re
import time

import numpy as np
import open_clip
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.abspath(__file__))
dev = (
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)
STOP = set(
    "a an the and or but of to in on at for with my me i im i'm is are was were be been it its this that so "
    "when you your we our they their he she his her just about after before from by as do does did have has had".split()
)


class Index:
    def __init__(
        self,
        model="ViT-B-16:openai",
        ckpt=None,
        clean_dir=f"{ROOT}/out/clean",
        cache=f"{ROOT}/out/index.pt",
        topic_weight=0.35,
        agent_weight=0.25,
    ):
        name, pt = model.split(":")
        self.model, _, self.pre = open_clip.create_model_and_transforms(
            name, pretrained=pt
        )
        if ckpt:
            self.model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        self.model = self.model.to(dev).eval()
        self.tok = open_clip.get_tokenizer(name)
        self.files = sorted(
            f
            for f in os.listdir(clean_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))
        )
        key = f"{model}|{ckpt}|{len(self.files)}"
        cached = torch.load(cache) if os.path.exists(cache) else None
        if cached and cached["key"] == key and cached["files"] == self.files:
            self.emb = cached["emb"].to(dev)
        else:
            embs = []
            with torch.no_grad():
                for i in range(0, len(self.files), 64):
                    b = torch.stack(
                        [
                            self.pre(Image.open(f"{clean_dir}/{f}").convert("RGB"))
                            for f in self.files[i : i + 64]
                        ]
                    )
                    embs.append(self.model.encode_image(b.to(dev)).float())
            self.emb = F.normalize(torch.cat(embs), dim=-1)
            torch.save({"key": key, "files": self.files, "emb": self.emb.cpu()}, cache)
        self.topic_weight = topic_weight
        self.agent_weight = agent_weight
        self._load_topics()

    def _load_agent_topics(self):
        """Free-form topics from fiftyone_meme.py --label (only the labeled subset)."""
        self.agent_emb = None
        self.agent_mask = None
        path = None
        for p in (
            f"{ROOT}/voxel51_100/agent_labels.jsonl",
            f"{ROOT}/../voxel51_100/agent_labels.jsonl",
        ):
            if os.path.exists(p):
                path = p
                break
        if not path:
            return
        by_stem = {}
        for line in open(path):
            try:
                d = json.loads(line)
            except Exception:
                continue
            topics = [t for t in (d.get("topics") or []) if t]
            if topics:
                by_stem[os.path.splitext(os.path.basename(d.get("file", "")))[0]] = topics
        if not by_stem:
            return
        n_top = max(len(v) for v in by_stem.values())
        dim = self.emb.shape[-1]
        emb = torch.zeros(len(self.files), n_top, dim, device=dev)
        mask = torch.zeros(len(self.files), n_top, dtype=torch.bool, device=dev)
        for i, f in enumerate(self.files):
            topics = by_stem.get(os.path.splitext(f)[0])
            if not topics:
                continue
            e = self.text([f"a meme about {t}" for t in topics])
            emb[i, : len(e)] = e
            mask[i, : len(e)] = True
        self.agent_emb, self.agent_mask = emb, mask

    def _load_topics(self):
        """Optional topic rerank (the video's +CLIP topic score).

        labels/memes_full.json is written by make_labels.py for every image it
        sees. Missing files simply get a zero topic score, so this never breaks
        search before the labels are regenerated on the full dataset.
        """
        self._load_agent_topics()
        path = f"{ROOT}/labels/memes_full.json"
        self.topic_mat = None
        self.topic_emb = None
        if not os.path.exists(path):
            return
        try:
            from make_labels import TOPICS
        except Exception:
            return
        keys = list(TOPICS)
        full = json.load(open(path))
        rows = []
        for f in self.files:
            rec = full.get(f) or full.get(os.path.splitext(f)[0]) or {}
            scores = rec.get("topic_scores") or {}
            rows.append([float(scores.get(k, 0.0)) for k in keys])
        self.topic_mat = torch.tensor(rows, dtype=torch.float32, device=dev)
        # One embedding per topic, using the same descriptive text as make_labels.py.
        self.topic_emb = self.text([f"a meme about {TOPICS[k]}" for k in keys])

    @torch.no_grad()
    def text(self, texts):
        return F.normalize(
            self.model.encode_text(self.tok(texts).to(dev)).float(), dim=-1
        )

    def search(self, query, k=5):
        q = self.text([query])
        s = (q @ self.emb.T)[0]
        if self.topic_weight and self.topic_mat is not None:
            # CLIP zero-shot distribution over topics, then the image's topic
            # distribution. This is the rerank that took top-3 from 70% to 80%.
            tq = (100 * (q @ self.topic_emb.T)[0]).softmax(-1)
            s = s + self.topic_weight * (self.topic_mat @ tq)
        if self.agent_weight and self.agent_emb is not None:
            # Free-form agent topics for the labeled subset; max over each
            # template's topics, then add to the CLIP score.
            sims = torch.einsum("d,ntd->nt", q[0], self.agent_emb)
            sims = sims.masked_fill(~self.agent_mask, -1.0)
            s = s + self.agent_weight * sims.max(1).values.clamp(min=0)
        top = s.topk(min(k, len(self.files)))
        return [
            (self.files[i], float(v))
            for v, i in zip(top.values.tolist(), top.indices.tolist())
        ]

    def word_importance(self, query, fname):
        """Similarity drop when each word is removed (leave-one-out)."""
        words = query.split()
        img = self.emb[self.files.index(fname)]
        variants = [query] + [
            " ".join(words[:i] + words[i + 1 :]) for i in range(len(words))
        ]
        s = (self.text(variants) @ img).tolist()
        return [(w, s[0] - s[i + 1]) for i, w in enumerate(words)]


def group_slots(lines, img_h):
    """Merge OCR lines stacked closely with similar height into one slot (a caption block)."""
    lines = sorted(lines, key=lambda l: (l["bbox"][1], l["bbox"][0]))
    slots = []
    for l in lines:
        x0, y0, x1, y1 = l["bbox"]
        h = max(1, y1 - y0)
        for s in slots:
            sx0, sy0, sx1, sy1 = s["bbox"]
            gap = y0 - sy1
            overlap = min(x1, sx1) - max(x0, sx0)
            if -0.3 * h < gap < 0.8 * h and overlap > 0 and 0.6 < h / s["line_h"] < 1.6:
                s["bbox"] = [min(x0, sx0), sy0, max(x1, sx1), max(y1, sy1)]
                s["lines"] += 1
                s["text"] += " " + l["text"]
                break
        else:
            slots.append(
                {
                    "bbox": [x0, y0, x1, y1],
                    "line_h": h,
                    "lines": 1,
                    "text": l["text"],
                    "color": l["color"],
                    "stroke": l["stroke"],
                }
            )
    # merge slots whose boxes overlap (fragments of one caption), keep the 4 largest
    merged = True
    while merged:
        merged = False
        for i in range(len(slots)):
            for j in range(i + 1, len(slots)):
                a, b = slots[i]["bbox"], slots[j]["bbox"]
                if min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(
                    a[1], b[1]
                ):
                    slots[i]["bbox"] = [
                        min(a[0], b[0]),
                        min(a[1], b[1]),
                        max(a[2], b[2]),
                        max(a[3], b[3]),
                    ]
                    slots[i]["text"] += " " + slots[j]["text"]
                    slots[i]["lines"] += slots[j]["lines"]
                    slots[i]["line_h"] = max(slots[i]["line_h"], slots[j]["line_h"])
                    del slots[j]
                    merged = True
                    break
            if merged:
                break
    # drop watermarks / usernames ("made with mematic", "imgflip.com", "u/name") and tiny text
    wm = re.compile(r"mematic|imgflip|\.com|^u/|^@|reddit", re.I)
    slots = [
        s
        for s in slots
        if s["line_h"] > 0.02 * img_h and not wm.search(s["text"].strip())
    ]
    area = lambda s: (s["bbox"][2] - s["bbox"][0]) * (s["bbox"][3] - s["bbox"][1])
    keep = sorted(
        sorted(slots, key=area, reverse=True)[:4],
        key=lambda s: (s["bbox"][1], s["bbox"][0]),
    )
    return keep


LLM_MODEL = "google/gemma-4-26b-a4b-it:free"  # via OpenRouter, only for templates with several text boxes


def where(s, W, H):
    x0, y0, x1, y1 = s["bbox"]
    cx, cy = (x0 + x1) / 2 / W, (y0 + y1) / 2 / H
    v = "top" if cy < 0.33 else "bottom" if cy > 0.66 else "middle"
    h = "left" if cx < 0.33 else "right" if cx > 0.66 else "center"
    return v if h == "center" else f"{v}-{h}"


def max_words(slot):
    return max(2, min(12, slot["lines"] * 4))


def wrap(draw, text, font, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=font) <= width or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = w
    return lines + ([cur] if cur else [])


def fit(draw, text, slot, W, H):
    """Largest font that fits the slot box. Returns (font, size, lines, readable)."""
    x0, y0, x1, y1 = slot["bbox"]
    w, h = max(1, min(W, x1) - max(0, x0)), max(1, min(H, y1) - max(0, y0))
    size = max(10, int(min(slot["line_h"] * 1.2, h)))
    while True:
        font = ImageFont.load_default(size)
        lines = wrap(draw, text.upper(), font, w)
        fits = all(draw.textlength(l, font=font) <= w for l in lines) and len(
            lines
        ) * size * 1.15 <= max(h, slot["line_h"] * 1.3)
        if fits or size <= 10:
            break
        size -= 2
    readable = fits and size >= max(12, 0.5 * slot["line_h"])  # no tiny text
    return font, size, lines, readable


def shorten_to_fit(query, slot, importance, img):
    """Full query if it fits; else drop the least important words (leave-one-out score), keeping word order."""
    d = ImageDraw.Draw(img)
    words = query.split()
    score = {i: dv for i, (_, dv) in enumerate(importance)}
    keep = list(range(len(words)))
    # stopwords go first, then by CLIP importance (lowest first)
    order = sorted(
        keep,
        key=lambda i: (
            re.sub(r"\W", "", words[i].lower()) not in STOP,
            score.get(i, 0),
        ),
    )
    for i in [None] + order:
        if i is not None:
            keep.remove(i)
        text = " ".join(words[j] for j in keep)
        if not keep or fit(d, text, slot, img.width, img.height)[3]:
            return text
    return query


def agent_meta(name):
    """Optional structured labels from fiftyone_meme.py --label.

    voxel51_100/agent_labels.jsonl has {file, moods, topics, search_queries,
    text_slots, tone}. Match by stem so .png (agent) and .webp (browser) work.
    """
    stem = os.path.splitext(os.path.basename(name))[0]
    for path in (
        f"{ROOT}/voxel51_100/agent_labels.jsonl",
        f"{ROOT}/../voxel51_100/agent_labels.jsonl",
    ):
        if not os.path.exists(path):
            continue
        for line in open(path):
            try:
                d = json.loads(line)
            except Exception:
                continue
            if os.path.splitext(os.path.basename(d.get("file", "")))[0] == stem:
                return d
    return {}


def llm_fill(query, slots, img, model=LLM_MODEL, meta=None):
    """Multi-box templates: a VLM sees the template + instructions and writes one line per box."""
    import base64
    import io

    import requests

    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY not set")
    im = img.copy()
    im.thumbnail((768, 768))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)

    meta = meta or {}
    tone = meta.get("tone") or "sarcastic, deadpan, self-deprecating"
    moods = ", ".join(meta.get("moods") or []) or "frustration, resignation"
    by_slot = {
        int(s.get("slot", i + 1)): s
        for i, s in enumerate(meta.get("text_slots") or [])
    }
    area = lambda s: (s["bbox"][2] - s["bbox"][0]) * (s["bbox"][3] - s["bbox"][1])
    main = max(range(len(slots)), key=lambda i: area(slots[i]))
    boxes = []
    for i, s in enumerate(slots):
        a = by_slot.get(i + 1, {})
        role = a.get("role") or (
            "main caption (setup or punchline)"
            if i == main
            else "short reaction/label"
        )
        pos = a.get("position") or where(s, img.width, img.height)
        words = a.get("max_words") or max_words(s)
        boxes.append(f"Box {i + 1} ({pos}): {role}, max {words} words")

    prompt = (
        f'Write meme text for this template about this situation: "{query}"\n'
        f"Tone: {tone}\n"
        f"Moods: {moods}\n"
        f"The template has {len(slots)} text boxes:\n"
        + "\n".join(boxes)
        + "\nUse what is happening in the picture and give each box the role it plays "
        "in this meme format. Keep it short and funny. Answer only in this format, "
        "one line per box:\n"
        + "\n".join(f"Box {i + 1}: <text>" for i in range(len(slots)))
    )
    payload = {
        "model": model,
        "max_tokens": 2000,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/jpeg;base64,"
                            + base64.b64encode(buf.getvalue()).decode()
                        },
                    },
                ],
            }
        ],
    }
    # Free OpenRouter models are rate-limited; retry 429/5xx instead of giving up.
    for attempt in range(3):
        r = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            timeout=90,
            headers={"Authorization": f"Bearer {key}"},
            json=payload,
        )
        if r.status_code == 429 and "free-models-per-day" in r.text:
            raise RuntimeError("OpenRouter free daily quota exhausted")
        if r.status_code == 429 or r.status_code >= 500:
            wait = 5 * (attempt + 1)
            print(f"  llm: HTTP {r.status_code}, retrying in {wait}s")
            time.sleep(wait)
            continue
        r.raise_for_status()
        break
    else:
        raise RuntimeError(f"OpenRouter kept returning {r.status_code}")
    txt = r.json()["choices"][0]["message"]["content"] or ""
    txt = "".join(
        ch for ch in txt if ch.isprintable() or ch == "\n"
    )  # drop junk code points
    got = {
        int(m.group(1)): m.group(2).strip().strip('"')
        for m in re.finditer(r"Box\s*(\d+)\s*:\s*(.+)", txt)
    }
    texts = [got.get(i + 1, "") for i in range(len(slots))]
    u = r.json().get("usage", {})
    print(
        f"  llm: {u.get('completion_tokens')} tokens ({(u.get('completion_tokens_details') or {}).get('reasoning_tokens')} reasoning), ${u.get('cost', 0):.5f}"
    )
    if not any(texts):
        raise RuntimeError(
            f"no box text in answer (finish_reason={r.json()['choices'][0].get('finish_reason')})"
        )
    return texts


def fill_slots(query, slots, importance, img, model=LLM_MODEL, meta=None, use_llm=True):
    """One box: full query, shortened by importance if it doesn't fit. Several boxes: LLM (keyword fallback)."""
    if len(slots) == 1:
        return [shorten_to_fit(query, slots[0], importance, img)], "query"
    if use_llm:
        try:
            return llm_fill(query, slots, img, model, meta=meta), "llm"
        except Exception as e:  # no key / network / bad answer -> old behaviour
            print(f"  LLM fill failed ({type(e).__name__}: {e}); using keywords")
    area = lambda s: (s["bbox"][2] - s["bbox"][0]) * (s["bbox"][3] - s["bbox"][1])
    main = max(range(len(slots)), key=lambda i: area(slots[i]))
    ranked = [
        w.strip(".,!?")
        for w, d in sorted(importance, key=lambda x: -x[1])
        if re.sub(r"\W", "", w.lower()) not in STOP
    ]
    out, k = [], 0
    for i in range(len(slots)):
        if i == main:
            out.append(shorten_to_fit(query, slots[i], importance, img))
        else:
            out.append(ranked[k] if k < len(ranked) else "")
            k += 1
    return out, "keywords"


def default_slot(img):
    """Templates with no detected text get one caption box across the top."""
    return {
        "bbox": [
            img.width * 0.05,
            img.height * 0.02,
            img.width * 0.95,
            img.height * 0.2,
        ],
        "line_h": img.height * 0.08,
        "lines": 2,
        "text": "",
        "color": [255, 255, 255],
        "stroke": [0, 0, 0],
    }


def render(img, slots, texts):
    """Classic meme style: white + black outline on images, black on light caption bars. Shrink to fit."""
    img = img.copy()
    d = ImageDraw.Draw(img)
    g = np.asarray(img.convert("L"))
    for s, t in zip(slots, texts):
        if not t:
            continue
        x0, y0, x1, y1 = [int(v) for v in s["bbox"]]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(img.width, x1), min(img.height, y1)
        w, h = max(1, x1 - x0), max(1, y1 - y0)
        bg = g[y0:y1, x0:x1]
        light_bar = bg.size and bg.mean() > 200 and bg.std() < 30
        fill, stroke = ((0, 0, 0), None) if light_bar else ((255, 255, 255), (0, 0, 0))
        font, size, lines, _ = fit(d, t, s, img.width, img.height)
        yy = y0 + (h - len(lines) * size * 1.15) / 2
        for ln in lines:
            tw = d.textlength(ln, font=font)
            d.text(
                (x0 + (w - tw) / 2, yy),
                ln,
                font=font,
                fill=fill,
                stroke_width=max(1, size // 12) if stroke else 0,
                stroke_fill=stroke,
            )
            yy += size * 1.15
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("-k", type=int, default=3)
    ap.add_argument("--model", default="ViT-B-16:openai")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--out", default=f"{ROOT}/out/search")
    ap.add_argument(
        "--llm", default=LLM_MODEL, help="OpenRouter model for multi-box templates"
    )
    ap.add_argument(
        "--topic-weight",
        type=float,
        default=0.35,
        help="topic rerank weight added to CLIP score (0 disables; needs labels/memes_full.json)",
    )
    ap.add_argument(
        "--agent-weight",
        type=float,
        default=0.25,
        help="agent-topic rerank weight (0 disables; needs voxel51_100/agent_labels.jsonl)",
    )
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
        texts, how = fill_slots(
            args.query, slots, imp, img, args.llm, meta=agent_meta(f)
        )
        render(img, slots, texts).save(f"{args.out}/{r + 1}_{stem}.png")
        json.dump(
            {
                "query": args.query,
                "template": f,
                "score": round(score, 4),
                "word_importance": [(w, round(v, 4)) for w, v in imp],
                "fill": how,
                "slots": [
                    {
                        "bbox": s["bbox"],
                        "font_px": s["line_h"],
                        "color": s["color"],
                        "stroke": s["stroke"],
                        "lines": s["lines"],
                        "prefill": t,
                    }
                    for s, t in zip(slots, texts)
                ],
            },
            open(f"{args.out}/{r + 1}_{stem}.json", "w"),
            indent=1,
        )
        print(f"{r + 1}. {f} score={score:.3f} slots={len(slots)} [{how}] {texts}")


if __name__ == "__main__":
    main()
