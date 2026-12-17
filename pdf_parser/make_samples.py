"""Create the demo PDFs under samples/ (samples/ is gitignored).

  python make_samples.py
  # attention.pdf      = "Attention Is All You Need" (complex table page)
  # resnet_2col.pdf    = ResNet paper (two-column pages)
  # resnet_scanned.pdf = page 0 of ResNet rasterised (no text layer)
"""

import argparse
import urllib.request
from pathlib import Path

import fitz

HERE = Path(__file__).resolve().parent
PAPERS = {
    "attention.pdf": "https://arxiv.org/pdf/1706.03762",
    "resnet_2col.pdf": "https://arxiv.org/pdf/1512.03385",
}

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(HERE / "samples"))
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

for name, url in PAPERS.items():
    p = out / name
    if p.exists():
        print("exists", p, flush=True)
        continue
    print("downloading", url, flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as r:
        p.write_bytes(r.read())
    print("wrote", p, flush=True)

src = fitz.open(out / "resnet_2col.pdf")
page = src[0]
pix = page.get_pixmap(dpi=150)
scanned = fitz.open()
pg = scanned.new_page(width=page.rect.width, height=page.rect.height)
pg.insert_image(pg.rect, pixmap=pix)
scanned.save(out / "resnet_scanned.pdf")
print("wrote", out / "resnet_scanned.pdf", flush=True)
