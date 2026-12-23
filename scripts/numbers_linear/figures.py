"""figures/numbers-linear/paper_vs_replication.{png,pdf}: paper (digitized vector PDF) vs replication, per layer.

Rows: Llama-2-7B, Llama-2-13B, Mistral-7B. Columns: the discriminative cells (MSE and AAcc on a, R² and MSE on o),
linear axes as in the paper (MSE in log2 units squared).
The dotted line marks the model-free digit-count predictor (trivial_baselines.csv) where it applies.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import figstyle as fs  # noqa: E402

R = ROOT / "data/results/numbers-linear"
cells = pd.read_csv(R / "fig2_fig3_replication.csv")
triv = pd.read_csv(R / "trivial_baselines.csv")
tb = triv[triv.predictor == "digit_count"].set_index(["target", "metric"]).value

MODELS = [("Llama-2-7B", 32), ("Llama-2-13B", 40), ("Mistral-7B", 32)]
COLS = [("a", "mse", "MSE on a", False), ("a", "accuracy", "AAcc on a", False),
        ("predicted", "r2", "R² on o", False), ("predicted", "mse", "MSE on o", False)]

fs.use_style()
fig, axs = plt.subplots(3, 4, figsize=(fs.TEXT_W, 5.6), layout="constrained", sharex=True)
for i, (m, L) in enumerate(MODELS):
    color = fs.model_color(m) if m != "Llama-2-13B" else fs.PALETTE.steel
    for j, (tgt, met, title, logy) in enumerate(COLS):
        ax = axs[i, j]
        d = cells[(cells.model == m) & (cells.target == tgt) & (cells.metric == met)].sort_values("layer")
        x = d.layer / L
        ax.plot(x, d.paper, ls="none", marker="o", ms=2.6, mfc="white", mec=fs.PALETTE.reference, mew=0.8)
        ax.plot(x, d.replication, color=color, lw=1.3)
        key = (tgt, "accuracy" if met == "accuracy" else met)
        if tgt == "a" and key in tb.index:
            ax.axhline(tb[key], color=fs.PALETTE.reference, lw=0.8, ls=":")
        if logy:
            ax.set_yscale("log")
        fs.clean_axes(ax, nbins=None if logy else 4)
        if i == 0:
            fs.panel_title(ax, title)
        if j == 0:
            ax.set_ylabel(m)
        if i == 2:
            ax.set_xlabel("Layer depth")
handles = [Line2D([], [], ls="none", marker="o", ms=3.5, mfc="white", mec=fs.PALETTE.reference, label="Paper (Fig 2/3)"),
           Line2D([], [], color=fs.PALETTE.ink if hasattr(fs.PALETTE, "ink") else "black", lw=1.3, label="Replication"),
           Line2D([], [], color=fs.PALETTE.reference, lw=0.8, ls=":", label="Digit count only")]
fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=fs.TYPE["legend"])
fig.canvas.draw()  # resolve constrained layout before the audit measures text
fs.finish(fig, ROOT / "figures/numbers-linear/paper_vs_replication")
