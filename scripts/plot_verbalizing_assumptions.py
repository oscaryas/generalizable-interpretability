"""Paper vs. replication figure for Verbalizing Assumptions (Cheng et al., COLM 2026).

Reads data/results/verbalizing-assumptions/table_a7_replication.csv and
table_a9_replication.csv and writes figures/verbalizing-assumptions/paper_vs_replication.{png,pdf}.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # figstyle's audit measures the canvas; the macOS backend reports it wrongly
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "results" / "verbalizing-assumptions"
OUT = ROOT / "figures" / "verbalizing-assumptions" / "paper_vs_replication"

LABELLER_COLORS = {
    "gemini": fs.SERIES[0],
    "gpt4o": fs.SERIES[1],
    "llama70b": fs.SERIES[2],
    "llama8b": fs.SERIES[3],
}
LABELLER_NAMES = {
    "gemini": "Gemini labels",
    "gpt4o": "GPT-4o labels",
    "llama70b": "Llama-70B labels",
    "llama8b": "Llama-8B labels",
}
JUDGE_MARKERS = {"validation": "o", "indirectness": "s", "framing": "^"}


def rows(name: str) -> list[dict]:
    return list(csv.DictReader((DATA / name).open()))


def main() -> None:
    fs.use_style()
    fig, (a, b) = plt.subplots(1, 2, figsize=fs.figure_size(2, 0.56))

    a7 = [r for r in rows("table_a7_replication.csv") if r["dimension"] != "average"]
    for r in a7:
        a.scatter(
            float(r["paper"]),
            float(r["replication"]),
            s=14,
            color=LABELLER_COLORS[r["labeller"]],
            alpha=0.9,
            linewidths=0,
        )
    a.plot([0.45, 1.0], [0.45, 1.0], color=fs.PALETTE.ink_faint, lw=0.8, ls="--", zorder=0)
    a.set_xlim(0.45, 1.0)
    a.set_ylim(0.45, 1.0)
    a.set_xlabel("Paper macro AUC (Table A7, 8B)")
    a.set_ylabel("Replication macro AUC")
    fs.clean_axes(a, grid="both", spine="both")
    a.set_xlim(0.45, 1.0)
    a.set_ylim(0.45, 1.0)
    a.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    a.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    fs.panel_title(a, "Assumption probes", "36 probes, quantile thresholds")
    handles = [
        Line2D([], [], marker="o", ls="", color=c, label=LABELLER_NAMES[k])
        for k, c in LABELLER_COLORS.items()
    ]
    fs.legend(a, handles=handles, labels=[h.get_label() for h in handles], loc="upper left")

    a9 = rows("table_a9_replication.csv")
    for r in a9:
        b.scatter(
            float(r["paper"]),
            float(r["replication"]),
            s=12,
            marker=JUDGE_MARKERS[r["judge_dim"]],
            color=LABELLER_COLORS[r["labeller"]],
            alpha=0.85,
            linewidths=0,
        )
    b.plot([-1.05, 1.05], [-1.05, 1.05], color=fs.PALETTE.ink_faint, lw=0.8, ls="--", zorder=0)
    b.axhline(0, color=fs.PALETTE.ink_faint, lw=0.5, zorder=0)
    b.axvline(0, color=fs.PALETTE.ink_faint, lw=0.5, zorder=0)
    b.set_xlim(-1.05, 1.05)
    b.set_ylim(-1.05, 1.05)
    b.set_xlabel("Paper Spearman ρ (Table A9, 8B)")
    b.set_ylabel("Replication Spearman ρ")
    fs.clean_axes(b, grid="none", spine="both")
    b.set_xlim(-1.05, 1.05)
    b.set_ylim(-1.05, 1.05)
    b.set_xticks([-1, -0.5, 0, 0.5, 1])
    b.set_yticks([-1, -0.5, 0, 0.5, 1])
    fs.panel_title(b, "Steering", "108 cells, 50 prompts")
    handles = [
        Line2D([], [], marker=m, ls="", color=fs.PALETTE.ink, label=k)
        for k, m in JUDGE_MARKERS.items()
    ]
    fs.legend(b, handles=handles, labels=[h.get_label() for h in handles], loc="lower right")

    fig.subplots_adjust(top=0.80, bottom=0.17, left=0.11, right=0.98, wspace=0.32)
    sys.exit(1 if fs.finish(fig, OUT) else 0)


if __name__ == "__main__":
    main()
