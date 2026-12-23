"""Digitise the paper's Fig 5 (cos(w_c, w_a) heatmaps) through its colour bar, the same way
data/results/candidate-targets/build_candidate_targets.py digitises Fig 3/4, and compare with the
cosine of the released probe weights (data/results/tool-necessity/released_probe_cosine.csv).

Usage: uv run --no-project --with pymupdf --with numpy python scripts/tool_necessity/digitize_cosine.py <arxiv_src_dir>
Writes data/results/tool-necessity/fig5_cosine_check.csv.
"""

import csv
import re
import sys
from pathlib import Path

import numpy as np
import pymupdf as fitz

ROOT = Path(__file__).resolve().parents[2]
SRC = Path(sys.argv[1])
MODELS = [("Qwen3-8B", 36), ("Qwen3-4B", 36), ("Llama-3.1-8B-Instruct", 32), ("Llama-3.2-3B-Instruct", 28)]
doc = fitz.open(SRC / "2605.14038/figs/probe_cosine_heatmap.pdf"); page = doc[0]
info = sorted(page.get_image_info(xrefs=True), key=lambda i: (round(i["bbox"][1] / 40), i["bbox"][0]))
bar = max(info, key=lambda i: i["height"] / i["width"])
cells = [i for i in info if i is not bar]
assert len(cells) == 8, len(cells)
cb = fitz.Pixmap(doc, bar["xref"]); cbarr = np.frombuffer(cb.samples, np.uint8).reshape(cb.h, cb.w, cb.n)[:, :, :3].astype(float)
cbcol = cbarr[:, cb.w // 2]
bx1 = bar["bbox"][2]
words = sorted((w for w in page.get_text("words") if re.fullmatch(r"[−-]?\d\.\d+", w[4]) and w[0] > bx1), key=lambda w: w[1])
tickval = [float(w[4].replace("−", "-")) for w in words]
ticky = [(w[1] + w[3]) / 2 for w in words]
if len(set(tickval)) < len(tickval):  # the minus glyph is a separate text span: re-sign ticks below the zero tick
    z = tickval.index(0.0)
    tickval = [v if i <= z else -v for i, v in enumerate(tickval)]
y0, y1 = bar["bbox"][1], bar["bbox"][3]
rows_y = y0 + (np.arange(cb.h) + 0.5) / cb.h * (y1 - y0)
cbval = np.interp(rows_y, ticky, tickval)  # ticky increases down the page; tickval decreases (top = +1)
rel = {}
for r in csv.DictReader(open(ROOT / "data/results/tool-necessity/released_probe_cosine.csv")):
    rel[(r["model"], r["dataset"], int(r["layer"]), int(r["position"]))] = float(r["value"])
out = []
for k, inf in enumerate(cells):
    model, L = MODELS[k % 4]; ds = "Arithmetic" if k < 4 else "TruthfulQA"
    pm = fitz.Pixmap(doc, inf["xref"]); arr = np.frombuffer(pm.samples, np.uint8).reshape(pm.h, pm.w, pm.n)[:, :, :3].astype(float)
    for t in range(20):
        for l in range(L):
            px = arr[int((t + 0.5) * pm.h / 20), int((l + 0.5) * pm.w / L)]
            v = float(cbval[np.argmin(((cbcol - px) ** 2).sum(1))])
            out.append(dict(model=model, dataset=ds, layer=l + 1, position=t - 20, paper_cos=round(v, 3),
                            released_weights_cos=rel[(model, ds, l + 1, t - 20)]))
with open(ROOT / "data/results/tool-necessity/fig5_cosine_check.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
print("ticks", tickval)
for model, L in MODELS:
    for ds in ("Arithmetic", "TruthfulQA"):
        s = [r for r in out if r["model"] == model and r["dataset"] == ds]
        p = np.array([r["paper_cos"] for r in s]); q = np.array([r["released_weights_cos"] for r in s])
        last = [r for r in s if r["position"] == -1 and r["layer"] >= L - 3]
        print(f"{model:22s} {ds:10s} corr={np.corrcoef(p, q)[0, 1]:.3f} mean|d|={np.abs(p - q).mean():.3f}  "
              f"K-1 last4 layers paper={[r['paper_cos'] for r in last]} released={[round(r['released_weights_cos'], 2) for r in last]}")
