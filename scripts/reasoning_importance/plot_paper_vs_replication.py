"""figures/reasoning-importance/paper_vs_replication.{png,pdf}: primary cells for every
model x dataset run. Three panels (context LW-MLP h=128, context Linear, no-context LW-MLP
h=128): paper vs rerun; the no-context panel adds the left-padding diagnostic (DS models).

Usage: uv run --with matplotlib python scripts/reasoning_importance/plot_paper_vs_replication.py
"""

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import figstyle as fs  # noqa: E402

D = ROOT / "data/results/reasoning-importance"
rows = list(csv.DictReader(open(D / "primary_cells.csv")))
S = {"gpt-oss-20b": "GPT-OSS", "DeepSeek-R1-Distill-Qwen-1.5B": "DS-1.5", "DeepSeek-R1-Distill-Qwen-7B": "DS-7",
     "DeepSeek-R1-Distill-Qwen-14B": "DS-14", "Olmo-3-7B-Think": "Olmo3"}
cells = [(m, ds) for ds in ["harp-standard", "math-500"] for m in S
         if any(r["model"] == m and r["dataset"] == ds for r in rows)]
labels = [f"{S[m]} {'HARP' if ds.startswith('harp') else 'MATH'}" for m, ds in cells]
panels = [("Context, All Layers, LW-MLP (h=128)", "Context, LW-MLP h=128"),
          ("Context, All Layers, Linear", "Context, Linear"),
          ("No Context, All Layers, LW-MLP (h=128)", "No context, LW-MLP")]

fs.use_style()
fig, axes = plt.subplots(1, 3, figsize=fs.figure_size(2, aspect=0.68), sharey=True)
y = list(range(len(cells)))[::-1]
for ax, (cfg, title) in zip(axes, panels):
    fs.clean_axes(ax, grid="x", spine="none")
    for yi, (m, ds) in zip(y, cells):
        for r in rows:
            if r["model"] != m or r["dataset"] != ds or r["setting"] != cfg:
                continue
            if r["group"] == "Baseline":
                ax.plot(float(r["paper"]), yi + 0.15, "o", ms=4, color=fs.PALETTE.reference)
                ax.errorbar(float(r["value"]), yi, xerr=float(r["sd"]), fmt="o", ms=4, color=fs.SERIES[0], lw=1)
            else:
                ax.errorbar(float(r["value"]), yi - 0.18, xerr=float(r["sd"]), fmt="s", ms=3.5,
                            color=fs.PALETTE.negative, lw=1)
    ax.set_title(title, loc="left")
    ax.set_xlim(50, 88)
    ax.axhline(4.5, color=fs.PALETTE.ink_faint, lw=0.5)
axes[0].set_yticks(y)
axes[0].set_yticklabels(labels)
axes[1].set_xlabel("Best eval accuracy over 30 epochs (%), mean ± sd over 3 seeds")
handles = [Line2D([], [], marker="o", ls="", color=fs.PALETTE.reference, label="Paper"),
           Line2D([], [], marker="o", ls="", color=fs.SERIES[0], label="Rerun (right padding)"),
           Line2D([], [], marker="s", ls="", color=fs.PALETTE.negative, label="Left-pad diagnostic (DS)")]
fs.legend(axes[0], handles, [h.get_label() for h in handles], loc="upper left", bbox=(0.0, -0.13), ncol=3)
fig.subplots_adjust(left=0.15, right=0.98, top=0.92, bottom=0.2, wspace=0.08)
fs.save(fig, ROOT / "figures/reasoning-importance/paper_vs_replication")
print("saved")
