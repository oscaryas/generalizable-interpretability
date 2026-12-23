"""figures/tool-necessity/paper_vs_replication.{png,pdf}: layer-mean MCC by token position for each
model x (necessity, action) x domain: paper (digitised), released probes on our features, our refit.

Usage: uv run --no-project --with matplotlib --with numpy python scripts/tool_necessity/plot_paper_vs_replication.py
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from figstyle import STAGE_COLORS, PALETTE, clean_axes, panel_title, save, use_style  # noqa: E402

use_style()
rows = list(csv.DictReader(open(ROOT / "data/results/tool-necessity/fig34_replication.csv")))
g = defaultdict(lambda: defaultdict(list))
for r in rows:
    key = (r["model"], r["probe"], r["dataset"])
    k = int(r["position"])
    if r["source"] == "released_probe":
        g[key][("paper", k)].append(float(r["paper_mcc"]))
        g[key][("released", k)].append(float(r["replication_mcc"]))
    elif r["source"] == "refit_pos_weight_mean":
        g[key][("refit", k)].append(float(r["replication_mcc"]))
models = ["Qwen3-8B", "Qwen3-4B", "Llama-3.1-8B-Instruct", "Llama-3.2-3B-Instruct"]
cols = [("necessity", "Arithmetic"), ("necessity", "TruthfulQA"), ("action", "Arithmetic"), ("action", "TruthfulQA")]
fig, axes = plt.subplots(4, 4, figsize=(7.2, 7.0), sharex=True, sharey=True)
K = np.arange(-20, 0)
style = {"paper": dict(color=STAGE_COLORS["paper"], lw=1.6, label="Paper (digitised)"),
         "released": dict(color=STAGE_COLORS["extension"], lw=1.1, ls="--", label="Released probes on our features"),
         "refit": dict(color=STAGE_COLORS["replication"], lw=1.4, label="Our refit (upstream probe.py)")}
for i, m in enumerate(models):
    for j, (kind, ds) in enumerate(cols):
        ax = axes[i, j]
        for src, kw in style.items():
            ax.plot(K, [np.mean(g[(m, kind, ds)][(src, k)]) for k in K], **kw)
        ax.axvspan(-20.5, -10.5, color=PALETTE.rule, alpha=0.35, lw=0, zorder=0)
        clean_axes(ax, nbins=4)
        ax.set_ylim(0, 1.0)
        if i == 0:
            panel_title(ax, f"{kind.capitalize()} · {ds}")
        if j == 0:
            ax.set_ylabel(m.replace("-Instruct", "") + "\nlayer-mean MCC")
        if i == 3:
            ax.set_xlabel("Token position K")
axes[0, 0].legend(loc="upper left", frameon=False, fontsize=6.5)
fig.tight_layout()
save(fig, ROOT / "figures/tool-necessity/paper_vs_replication")
print("saved")
