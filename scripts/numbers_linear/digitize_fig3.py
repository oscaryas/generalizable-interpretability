"""Read Fig 3 (AAcc and MSE per layer, targets a, b, o) from the vector PDFs in the arXiv source of 2401.03735.

Same method and colour legend as data/results/candidate-targets/build_candidate_targets.py::numbers_linear
(which read Fig 2). The legend mapping is confirmed by upstream src/draw.py: hue order follows
models = ['llama-2-7b', 'llama-2-13b', 'Mistral-7B'] under seaborn's default 'deep' palette
(blue, orange, green).

Usage: uv run --with pymupdf --with numpy python digitize_fig3.py <arxiv_src_dir>/2401.03735 <out.csv>
(arXiv source v4, sha256 of the tarball bd348c3684f594fef0d97ca0170f075df5d0991d62a121688cfd9674f63b479a.)
data/results/numbers-linear/paper_targets.csv = the Fig 2 rows of
data/results/candidate-targets/numbers-linear_targets.csv, unchanged, followed by these Fig 3 rows.
"""
import csv
import re
import sys
from pathlib import Path

import numpy as np
import pymupdf as fitz

SRC, OUT = Path(sys.argv[1]), sys.argv[2]
LEGEND = {(0.3, 0.45, 0.69): "Llama-2-7B", (0.87, 0.52, 0.32): "Llama-2-13B", (0.33, 0.66, 0.41): "Mistral-7B"}
COLS = ["paper", "figure", "model", "dataset", "setting", "metric", "x", "value", "err", "value_type", "source_file"]


def polylines(page):
    out = {}
    for d in page.get_drawings():
        c = d.get("color")
        if not c or c == (1.0, 1.0, 1.0) or max(c) - min(c) < 0.05:
            continue
        segs = [it for it in d["items"] if it[0] == "l"]
        if len(segs) < 5:
            continue
        out[tuple(round(v, 2) for v in c)] = [(segs[0][1].x, segs[0][1].y)] + [(s[2].x, s[2].y) for s in segs]
    return out


def axis_from_words(page, pattern, axis):
    ws = [w for w in page.get_text("words") if re.fullmatch(pattern, w[4])]
    if axis == "y":
        x0 = min(w[0] for w in ws); ws = [w for w in ws if abs(w[0] - x0) < 8]
        pos = [(w[1] + w[3]) / 2 for w in ws]
    else:
        y0 = max(w[1] for w in ws); ws = [w for w in ws if abs(w[1] - y0) < 4]
        pos = [(w[0] + w[2]) / 2 for w in ws]
    val = [float(w[4]) for w in ws]
    a, b = np.polyfit(pos, val, 1)
    return (lambda p: a * p + b), float(np.max(np.abs(np.polyval([a, b], pos) - val)))


rows = []
for metric in ["accuracy", "mse"]:
    for tgt in ["a", "b", "predicted"]:
        f = f"{metric}_trend_{tgt}.pdf"
        page = fitz.open(SRC / "figures/main" / f)[0]
        fy, ry = axis_from_words(page, r"\d+(\.\d+)?", "y")
        fx, rx = axis_from_words(page, r"\d\.\d+", "x")
        assert ry < 1e-3 and rx < 0.01, (f, ry, rx)
        lines = polylines(page)
        assert set(lines) == set(LEGEND), (f, list(lines))
        for c, pts in lines.items():
            m = LEGEND[c]; n = len(pts)
            assert n in (32, 40), (f, m, n)
            for i, (x, y) in enumerate(pts):
                rows.append(dict(paper="numbers-linear", figure="Fig 3", model=m, dataset="addition, 2-10 digits",
                                 setting=f"target {tgt}; layer {i} of {n}; depth {fx(x):.3f}", metric=metric, x=i,
                                 value=round(fy(y), 5), value_type="vector_pdf", source_file=f))

with open(OUT, "w", newline="") as fh:
    w = csv.DictWriter(fh, COLS); w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k, "") for k in COLS})
print(len(rows), "rows ->", OUT)
