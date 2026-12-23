"""figures/reasoning-importance/ds15_math500_all_configs.{png,pdf}: DS-1.5B MATH-500, all 20
Table 3 configs. Paper vs. released score file vs. our rerun (right padding, transformers 5)
vs. the left-padding diagnostic (no-context rows only).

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
base = {r["config"]: r for r in csv.DictReader(open(D / "baseline_replication_DS-1.5_math-500.csv"))}
left = {r["config"]: r for r in csv.DictReader(open(D / "diagnostic_leftpad_noctx_DS-1.5_math-500.csv"))}
configs = list(base)

fs.use_style()
fig, ax = plt.subplots(figsize=fs.figure_size(2, aspect=0.95))
fs.clean_axes(ax, grid="x", spine="none")
y = list(range(len(configs)))[::-1]
for yi, c in zip(y, configs):
    b = base[c]
    ax.errorbar(float(b["paper_mean"]), yi + 0.18, xerr=float(b["paper_std"]), fmt="o", ms=4,
                color=fs.PALETTE.reference, capsize=0, lw=1)
    ax.plot(float(b["released_file_mean"]), yi + 0.18, marker="|", ms=8, color=fs.PALETTE.ink_faint)
    ax.errorbar(float(b["replication_mean"]), yi - 0.05, xerr=float(b["replication_std"]), fmt="o", ms=4,
                color=fs.SERIES[0], capsize=0, lw=1)
    if c in left:
        l = left[c]
        ax.errorbar(float(l["replication_mean"]), yi - 0.25, xerr=float(l["replication_std"]), fmt="s", ms=3.5,
                    color=fs.PALETTE.negative, capsize=0, lw=1)
ax.set_yticks(y)
ax.set_yticklabels([c.replace(", All Layers,", ":") for c in configs])
ax.axhline(9.5, color=fs.PALETTE.ink_faint, lw=0.5)
ax.set_xlabel("Best eval accuracy over 30 epochs (%), mean ± sd over seeds 42/43/44")
fs.reference_line(ax, 50, horizontal=False)
handles = [
    Line2D([], [], marker="o", ls="", color=fs.PALETTE.reference, label="Paper (Table 3)"),
    Line2D([], [], marker="|", ls="", ms=8, color=fs.PALETTE.ink_faint, label="Released score file"),
    Line2D([], [], marker="o", ls="", color=fs.SERIES[0], label="Rerun, released labels (right padding)"),
    Line2D([], [], marker="s", ls="", color=fs.PALETTE.negative, label="Diagnostic: left padding (no context)"),
]
fs.legend(ax, handles, [h.get_label() for h in handles], loc="upper left", bbox=(0.0, -0.09), ncol=2)
ax.set_title("DS-R1-Distill-Qwen-1.5B, MATH-500", loc="left")
fig.tight_layout()
fs.save(fig, ROOT / "figures/reasoning-importance/ds15_math500_all_configs")
print("saved")
