"""Paper targets for four candidate studies, rebuilt from each paper's arXiv LaTeX source.

Usage:  uv run --with pymupdf --with matplotlib python build_candidate_targets.py <arxiv_src_dir>
where <arxiv_src_dir> holds the extracted sources of 2602.07812, 2605.14038, 2604.18307, 2401.03735
(curl -L https://arxiv.org/src/<id> | tar -xz -C <dir>/<id>).

value_type:
  table_exact      number copied from a LaTeX table
  vector_pdf       read from plotted line coordinates in the vector figure (exact up to float rounding)
  raster_colormap  heatmap cell colour inverted through the figure's own colour bar (about ±0.03 MCC; the bar norm is non-linear)
"""
import csv, re, sys
from pathlib import Path
import numpy as np
import pymupdf as fitz
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = Path(sys.argv[1])
HERE = Path(__file__).resolve().parent
FIGS = HERE.parents[2] / "figures" / "candidate-targets"
FIGS.mkdir(parents=True, exist_ok=True)
COLS = ["paper", "figure", "model", "dataset", "setting", "metric", "x", "value", "err", "value_type", "source_file"]


def write(name, rows):
    with open(HERE / f"{name}_targets.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, COLS); w.writeheader()
        for r in rows: w.writerow({k: r.get(k, "") for k in COLS})
    print(name, len(rows), "rows")


def polylines(page):
    """coloured data polylines -> {rgb: [(x,y),...]}; skips white grid, grey frame and short legend swatches."""
    out = {}
    for d in page.get_drawings():
        c = d.get("color")
        if not c or c == (1.0, 1.0, 1.0) or max(c) - min(c) < 0.05: continue
        segs = [it for it in d["items"] if it[0] == "l"]
        if len(segs) < 5: continue
        pts = [(segs[0][1].x, segs[0][1].y)] + [(s[2].x, s[2].y) for s in segs]
        out[tuple(round(v, 2) for v in c)] = pts
    return out


def axis_from_words(page, pattern, axis):
    """linear map from page coordinate to data value, fitted on numeric tick labels."""
    ws = [w for w in page.get_text("words") if re.fullmatch(pattern, w[4])]
    if axis == "y":
        x0 = min(w[0] for w in ws); ws = [w for w in ws if abs(w[0] - x0) < 8]
        pos = [(w[1] + w[3]) / 2 for w in ws]
    else:
        y0 = max(w[1] for w in ws); ws = [w for w in ws if abs(w[1] - y0) < 4]
        pos = [(w[0] + w[2]) / 2 for w in ws]
    val = [float(w[4]) for w in ws]
    a, b = np.polyfit(pos, val, 1)
    resid = np.max(np.abs(np.polyval([a, b], pos) - val))
    return (lambda p: a * p + b), resid


# ---------------------------------------------------------------- 1. LLMs Know More About Numbers (2602.07812)
def numbers_know_more():
    P = "llms-know-more-numbers"; rows = []
    t1 = {"GPT-4.1": (94.19, None), "GPT-4.1-mini": (92.12, None),
          "DeepSeek-R1-Distill-Llama-8B": (57.81, 95.62), "DeepSeek-R1-Distill-Qwen-7B": (64.19, 97.38),
          "Llama-2-7b": (50.81, 98.44), "Llama-3.1-8B-Instruct": (55.06, 94.81), "Mistral-7B-v0.1": (50.00, 96.44),
          "OLMo-2-1124-7B": (53.44, 93.50), "Qwen3-8B": (70.00, 98.88)}
    for m, (v, p) in t1.items():
        rows.append(dict(paper=P, figure="Table 1", model=m, dataset="cross-notation", setting="one-shot prompt",
                         metric="verbalization_acc_pct", value=v, value_type="table_exact", source_file="acl_latex.tex"))
        if p is not None:
            rows.append(dict(paper=P, figure="Table 1", model=m, dataset="cross-notation", setting="linear classifier, layer not stated",
                             metric="probing_acc_pct", value=p, value_type="table_exact", source_file="acl_latex.tex"))
    # Fig 4: logistic classifier accuracy vs layer depth. Legend order = seaborn palette order.
    f = "classification_last_token_acc.pdf"
    page = fitz.open(SRC / "2602.07812/figures" / f)[0]
    fy, ry = axis_from_words(page, r"\d\.\d", "y"); fx, rx = axis_from_words(page, r"\d\.\d", "x")
    assert ry < 0.01 and rx < 0.01, (ry, rx)
    legend = ["DeepSeek-R1-Distill-Llama-8B", "DeepSeek-R1-Distill-Qwen-7B", "Llama-2-7b-hf", "Llama-3.1-8B-Instruct",
              "Mistral-7B-v0.1", "OLMo-2-1124-7B-Instruct", "Qwen3-8B"]
    palette = [(0.3, 0.45, 0.69), (0.87, 0.52, 0.32), (0.33, 0.66, 0.41), (0.77, 0.31, 0.32), (0.51, 0.45, 0.7),
               (0.58, 0.47, 0.38), (0.85, 0.55, 0.76)]
    lines = polylines(page)
    curves = {}
    for m, c in zip(legend, palette):
        pts = lines[c]; n = len(pts)
        curves[m] = [(i, fx(x), fy(y)) for i, (x, y) in enumerate(pts)]
        for i, d, v in curves[m]:
            rows.append(dict(paper=P, figure="Fig 4", model=m, dataset="cross-notation", setting=f"layer {i} of {n}; depth {d:.3f}",
                             metric="classifier_acc", x=i, value=round(v, 4), value_type="vector_pdf", source_file=f))
    write(P, rows)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw=dict(width_ratios=[1.1, 1]))
    ms = [m for m in t1 if t1[m][1] is not None]
    y = np.arange(len(ms))
    ax[0].barh(y + 0.2, [t1[m][1] for m in ms], 0.4, color="#2b6cb0", label="Linear probe (hidden states)")
    ax[0].barh(y - 0.2, [t1[m][0] for m in ms], 0.4, color="#c05621", label="Verbalized (one-shot)")
    for i, m in enumerate(ms):
        ax[0].text(t1[m][1] + 0.5, i + 0.2, f"{t1[m][1]:.1f}", va="center", fontsize=8)
        ax[0].text(t1[m][0] + 0.5, i - 0.2, f"{t1[m][0]:.1f}", va="center", fontsize=8)
    ax[0].axvline(50, ls="--", c="grey", lw=1); ax[0].text(50.5, len(ms) - 0.4, "chance", fontsize=8, color="grey")
    ax[0].axvline(94.19, ls=":", c="k", lw=1); ax[0].text(93.9, len(ms) - 0.4, "GPT-4.1 verbalized 94.2", fontsize=7.5, ha="right")
    ax[0].set_yticks(y, ms, fontsize=8.5); ax[0].set_xlim(40, 105); ax[0].set_ylim(-0.6, len(ms) - 0.1); ax[0].set_xlabel("Accuracy on cross-notation comparison (%)")
    ax[0].set_title("Table 1: probes know, models can't say", fontsize=10.5, loc="left"); ax[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False)
    for m, c in zip(legend, palette):
        d = curves[m]; ax[1].plot([p[1] for p in d], [p[2] for p in d], color=c, lw=1.8, label=m)
    ax[1].axhline(0.5, ls="--", c="grey", lw=1)
    ax[1].set_xlabel("Layer depth (layer / last layer)"); ax[1].set_ylabel("Logistic-probe accuracy (last prompt token)")
    ax[1].set_title("Fig 4: probe accuracy across layers", fontsize=10.5, loc="left"); ax[1].legend(fontsize=7.5, loc="lower right")
    ax[1].grid(alpha=0.3)
    fig.suptitle("LLMs Know More About Numbers than They Can Say (Yuchi, Du, Eisner; EACL 2026) — replication targets", fontsize=12, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(FIGS / f"{P}.png", dpi=200); plt.close(fig)


# ---------------------------------------------------------------- 2. Model-Adaptive Tool Necessity (2605.14038)
def tool_necessity():
    P = "tool-necessity"; rows = []
    models = [("Qwen3-8B", 36), ("Qwen3-4B", 36), ("Llama-3.1-8B-Instruct", 32), ("Llama-3.2-3B-Instruct", 28)]
    grids = {}
    for kind, f in [("necessity", "probe_necessity_heatmap.pdf"), ("action", "probe_action_heatmap.pdf")]:
        doc = fitz.open(SRC / "2605.14038/figs" / f); page = doc[0]
        info = sorted(page.get_image_info(xrefs=True), key=lambda i: (round(i["bbox"][1] / 40), i["bbox"][0]))
        bar = max(info, key=lambda i: i["height"] / i["width"])
        cells = [i for i in info if i is not bar]
        assert len(cells) == 8, len(cells)
        # colour bar: rows (top -> bottom) mapped to values through its tick labels
        cb = fitz.Pixmap(doc, bar["xref"]); cbarr = np.frombuffer(cb.samples, np.uint8).reshape(cb.h, cb.w, cb.n)[:, :, :3].astype(float)
        cbcol = cbarr[:, cb.w // 2]
        # the colour bar's norm is not linear (tick spacing is uneven), so map piecewise-linearly
        # through the drawn tick marks, pairing each mark with its label by vertical order.
        bx1 = bar["bbox"][2]
        marks = sorted(d["rect"].y0 for d in page.get_drawings()
                       if abs(d["rect"].x0 - bx1) < 1.5 and d["rect"].height < 0.1 and d["rect"].width < 5)
        labels = sorted((w[1] + w[3]) / 2 for w in page.get_text("words") if re.fullmatch(r"-?\d\.\d+", w[4]) and w[0] > bx1)
        tickval = [float(w[4]) for w in sorted((w for w in page.get_text("words")
                   if re.fullmatch(r"-?\d\.\d+", w[4]) and w[0] > bx1), key=lambda w: w[1])]
        assert len(marks) == len(labels) == len(tickval), (marks, labels)
        y0, y1 = bar["bbox"][1], bar["bbox"][3]
        rows_y = y0 + (np.arange(cb.h) + 0.5) / cb.h * (y1 - y0)
        my, mv = np.array(marks[::-1]), np.array(tickval[::-1])  # increasing page y = decreasing value
        cbval = np.interp(rows_y, my, mv)
        lo, hi = rows_y > my[-1], rows_y < my[0]  # extrapolate beyond the end ticks with the end segments' slope
        cbval[lo] = mv[-1] + (rows_y[lo] - my[-1]) * (mv[-1] - mv[-2]) / (my[-1] - my[-2])
        cbval[hi] = mv[0] + (rows_y[hi] - my[0]) * (mv[1] - mv[0]) / (my[1] - my[0])
        for k, inf in enumerate(cells):
            model, L = models[k % 4]; ds = "Arithmetic" if k < 4 else "TruthfulQA"
            pm = fitz.Pixmap(doc, inf["xref"]); arr = np.frombuffer(pm.samples, np.uint8).reshape(pm.h, pm.w, pm.n)[:, :, :3].astype(float)
            g = np.zeros((20, L))
            for t in range(20):
                for l in range(L):
                    px = arr[int((t + 0.5) * pm.h / 20), int((l + 0.5) * pm.w / L)]
                    g[t, l] = cbval[np.argmin(((cbcol - px) ** 2).sum(1))]
                    rows.append(dict(paper=P, figure="Fig 3" if kind == "necessity" else "Fig 4", model=model, dataset=ds,
                                     setting=f"{kind} probe; token {t - 20}; layer {l + 1}", metric="mcc", x=l + 1,
                                     value=round(g[t, l], 3), value_type="raster_colormap", source_file=f))
            grids[(kind, model, ds)] = g
    t1 = {("Qwen3-8B", "Arithmetic"): 41.7, ("Qwen3-8B", "TruthfulQA"): 31.1, ("Qwen3-4B", "Arithmetic"): 26.5,
          ("Qwen3-4B", "TruthfulQA"): 41.8, ("Llama-3.1-8B-Instruct", "Arithmetic"): 38.5, ("Llama-3.1-8B-Instruct", "TruthfulQA"): 30.8,
          ("Llama-3.2-3B-Instruct", "Arithmetic"): 54.0, ("Llama-3.2-3B-Instruct", "TruthfulQA"): 32.8}
    for (m, d), v in t1.items():
        rows.append(dict(paper=P, figure="Table 1", model=m, dataset=d, setting="necessity-action mismatch",
                         metric="mismatch_pct", value=v, value_type="table_exact", source_file="tabs-and-figs-tex/call_or_not.tex"))
    t2 = {("Qwen3-8B", "Arithmetic"): (41.58, 9.42), ("Qwen3-8B", "TruthfulQA"): (30.49, 19.92),
          ("Llama-3.1-8B-Instruct", "Arithmetic"): (37.83, 14.75), ("Llama-3.1-8B-Instruct", "TruthfulQA"): (28.66, 15.85)}
    for (m, d), (b0, b1) in t2.items():
        for s, v in [("before", b0), ("after probe-guided decoding", b1)]:
            rows.append(dict(paper=P, figure="Table 2", model=m, dataset=d, setting=s, metric="misaligned_pct",
                             value=v, value_type="table_exact", source_file="secs/diagnosis.tex"))
    write(P, rows)

    fig = plt.figure(figsize=(15, 7.2))
    gs = fig.add_gridspec(3, 5, width_ratios=[1, 1, 1, 1, 1.35], height_ratios=[1, 1, 0.08], hspace=0.55, wspace=0.45)
    for r, ds in enumerate(["Arithmetic", "TruthfulQA"]):
        for c, (m, L) in enumerate(models):
            ax = fig.add_subplot(gs[r, c]); g = grids[("necessity", m, ds)]
            im = ax.imshow(g, cmap="RdBu", vmin=0, vmax=0.7, aspect="auto", extent=[0.5, L + 0.5, -0.5, -20.5])
            ax.set_yticks([-1, -4, -8, -12, -16, -20]); ax.tick_params(labelsize=7)
            frac = (g >= 0.4).mean() * 100
            ax.set_title(f"{m}\n{ds} · {frac:.0f}% cells MCC≥0.4", fontsize=8.5)
            if c == 0: ax.set_ylabel("Token position", fontsize=8)
            if r == 1: ax.set_xlabel("Layer", fontsize=8)
    cax = fig.add_subplot(gs[2, 0:4]); fig.colorbar(im, cax=cax, orientation="horizontal").set_label("Necessity-probe MCC (held-out 30%)", fontsize=8.5)
    ax = fig.add_subplot(gs[0, 4]); labels = [f"{m.split('-Instruct')[0]}\n{d}" for (m, d) in t1]
    ax.barh(range(8), list(t1.values()), color=["#2b6cb0" if d == "Arithmetic" else "#c05621" for (_, d) in t1])
    for i, v in enumerate(t1.values()): ax.text(v + 0.5, i, f"{v}", va="center", fontsize=7.5)
    ax.set_yticks(range(8), labels, fontsize=7); ax.invert_yaxis(); ax.set_xlim(0, 62)
    ax.set_title("Table 1: necessity–action mismatch (%)", fontsize=9, loc="left")
    ax = fig.add_subplot(gs[1, 4]); y = np.arange(4)
    ax.barh(y - 0.2, [v[0] for v in t2.values()], 0.4, color="#a0aec0", label="before")
    ax.barh(y + 0.2, [v[1] for v in t2.values()], 0.4, color="#2f855a", label="probe-guided decoding")
    for i, (b0, b1) in enumerate(t2.values()):
        ax.text(b0 + 0.5, i - 0.2, f"{b0}", va="center", fontsize=7); ax.text(b1 + 0.5, i + 0.2, f"{b1}", va="center", fontsize=7)
    ax.set_yticks(y, [f"{m.split('-Instruct')[0]}\n{d}" for (m, d) in t2], fontsize=7); ax.invert_yaxis(); ax.set_xlim(0, 50)
    ax.set_title("Table 2: misaligned tool use (%)", fontsize=9, loc="left"); ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False)
    fig.suptitle("Model-Adaptive Tool Necessity Reveals the Knowing-Doing Gap (Cheng et al.; NeurIPS 2026) — replication targets\n"
                 "Fig 3 heatmaps rebuilt from the paper's raster by inverting its colour bar (piecewise-linear through its ticks, about ±0.03 MCC)", fontsize=11, x=0.01, ha="left")
    fig.savefig(FIGS / f"{P}.png", dpi=200, bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------- 3. Reasoning Models Know What's Important (2604.18307)
def reasoning_importance():
    P = "reasoning-importance"; rows = []
    models = ["GPT-OSS-20B", "DS-R1-Qwen-1.5B", "DS-R1-Qwen-7B", "DS-R1-Qwen-14B", "Olmo-3-7B-Think"]
    T = {  # Tables 2-3 (appendix probe search), mean ± std over 3 seeds
        ("HARP", "context", "LW-MLP h=128"): [(80.0, .2), (80.6, 1.1), (82.5, .2), (82.5, .3), (81.6, .6)],
        ("HARP", "context", "Linear"): [(73.0, .6), (75.6, 1.0), (77.8, 1.0), (77.6, .3), (75.0, .6)],
        ("HARP", "no context", "LW-MLP h=128"): [(68.9, .3), (56.7, .9), (57.3, .1), (72.7, .5), (70.5, .6)],
        ("MATH-500", "context", "LW-MLP h=128"): [(83.8, 1.0), (80.5, .9), (83.5, 1.9), (80.5, 2.2), (82.8, 1.9)],
        ("MATH-500", "context", "Linear"): [(78.0, 1.2), (75.8, 3.8), (82.9, .9), (74.0, 3.1), (78.3, .5)],
        ("MATH-500", "no context", "LW-MLP h=128"): [(75.6, 2.0), (57.6, 2.6), (60.3, 1.1), (61.5, 1.5), (72.3, .6)],
    }
    for (ds, ctx, probe), vals in T.items():
        for m, (v, e) in zip(models, vals):
            rows.append(dict(paper=P, figure="Tables 2-3 (Fig 2 activation bars)", model=m, dataset=ds, setting=f"{ctx}; {probe}; all layers",
                             metric="accuracy_pct", value=v, err=e, value_type="table_exact", source_file="arxiv_version.tex"))
    rnd = {"HARP": [82.6, 82.1, 81.4, 79.6, 80.9], "MATH-500": [80.1, 78.1, 77.8, 74.9, 77.1]}
    for ds, vals in rnd.items():
        for m, v in zip(models, vals):
            rows.append(dict(paper=P, figure="Table 8", model=m, dataset=ds, setting="context; labels from random-greedy baseline",
                             metric="accuracy_pct", value=v, value_type="table_exact", source_file="arxiv_version.tex"))
    write(P, rows)

    fig, axs = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True)
    styles = [(("no context", "LW-MLP h=128"), "#f6ad55", "Activations, step only (LW-MLP)"),
              (("context", "Linear"), "#90cdf4", "Activations, full context (linear)"),
              (("context", "LW-MLP h=128"), "#9b2c2c", "Activations, full context (LW-MLP, headline)")]
    x = np.arange(5)
    for ax, ds in zip(axs, ["HARP", "MATH-500"]):
        for k, ((ctx, probe), col, lab) in enumerate(styles):
            v = T[(ds, ctx, probe)]
            ax.bar(x + (k - 1) * 0.27, [a for a, _ in v], 0.27, yerr=[e for _, e in v], color=col, label=lab, capsize=2)
            if k == 2:
                for i, (a, e) in enumerate(v): ax.text(i + 0.27, a + e + 0.6, f"{a:.1f}", ha="center", fontsize=7.5)
        ax.axhline(50, ls="--", c="grey", lw=1); ax.axhline(80, ls=":", c="#9b2c2c", lw=0.8)
        ax.set_xticks(x, models, fontsize=8, rotation=12); ax.set_ylim(45, 92); ax.set_title(ds, fontsize=11)
        ax.grid(axis="y", alpha=0.3)
    axs[0].set_ylabel("Removable vs important step accuracy (%)\nmean ± std, 3 seeds")
    axs[0].legend(fontsize=7.5, loc="upper left")
    fig.suptitle("Reasoning Models Know What's Important (Nikankin et al., 2026) — replication targets (Fig 2 activation bars, exact from Tables 2-3)",
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(FIGS / f"{P}.png", dpi=200); plt.close(fig)


# ---------------------------------------------------------------- 4. LMs Encode the Value of Numbers Linearly (2401.03735)
def numbers_linear():
    P = "numbers-linear"; rows = []
    legend = {(0.3, 0.45, 0.69): "Llama-2-7B", (0.87, 0.52, 0.32): "Llama-2-13B", (0.33, 0.66, 0.41): "Mistral-7B"}
    panels = [(m, t) for m in ["pearson", "r2"] for t in ["a", "b", "predicted"]]
    data = {}
    for metric, tgt in panels:
        f = f"{metric}_trend_{tgt}.pdf"; page = fitz.open(SRC / "2401.03735/figures/main" / f)[0]
        fy, ry = axis_from_words(page, r"\d\.\d+", "y"); fx, rx = axis_from_words(page, r"\d\.\d+", "x")
        assert ry < 1e-3 and rx < 0.01, (f, ry, rx)
        for c, pts in polylines(page).items():
            m = legend[c]; n = len(pts)
            data[(metric, tgt, m)] = [(fx(x), fy(y)) for x, y in pts]
            for i, (x, y) in enumerate(pts):
                rows.append(dict(paper=P, figure="Fig 2", model=m, dataset="addition, 2-10 digits", setting=f"target {tgt}; layer {i} of {n}; depth {fx(x):.3f}",
                                 metric=metric, x=i, value=round(fy(y), 5), value_type="vector_pdf", source_file=f))
    write(P, rows)

    fig, axs = plt.subplots(2, 3, figsize=(13, 6.6))
    names = {"a": "input number a", "b": "input number b", "predicted": "model's answer o"}
    for ax, (metric, tgt) in zip(axs.flat, panels):
        for c, m in legend.items():
            d = data[(metric, tgt, m)]; ax.plot([p[0] for p in d], [p[1] for p in d], color=c, lw=1.8, label=m)
        lo = min(p[1] for c, m in legend.items() for p in data[(metric, tgt, m)][1:])
        ax.set_ylim(lo - 0.15 * (1 - lo), 1 + 0.05 * (1 - lo))
        ax.set_title(f"{'Pearson ρ' if metric == 'pearson' else 'Out-of-sample R²'} · {names[tgt]}", fontsize=9.5, loc="left")
        ax.grid(alpha=0.3); ax.tick_params(labelsize=8)
    for ax in axs[1]: ax.set_xlabel("Layer depth")
    axs[0, 0].legend(fontsize=8); fig.text(0.01, 0.005, "Layer-0 values sit below the axis range in some panels (see CSV). Ridge (λ=0.1) on log2 value, last digit token / last input token.", fontsize=8)
    fig.suptitle("Language Models Encode the Value of Numbers Linearly (Zhu, Dai, Sui; arXiv 2401.03735) — replication targets (Fig 2, vector-exact)",
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.02, 1, 1)); fig.savefig(FIGS / f"{P}.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    numbers_know_more(); tool_necessity(); reasoning_importance(); numbers_linear()
