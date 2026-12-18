"""Figures for the Emergent Response Planning replication (figures/emergent-response-planning/)."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import figstyle as fs  # noqa: E402

R = ROOT / "data/results/emergent-response-planning"
OUT = ROOT / "figures/emergent-response-planning"
BASE_MODELS = [("Llama-3-8B-Instruct", fs.PALETTE.steel, True), ("Llama-3-8B", fs.PALETTE.steel, False),
               ("Qwen2-7B-Instruct", fs.PALETTE.accent, True), ("Qwen2-7B", fs.PALETTE.accent, False)]
CELLS = [("UltraChat", "UltraChat"), ("UltraChat", "AlpacaEval"), ("GSM8K", "GSM8K"), ("GSM8K", "MATH"),
         ("TinyStories", "TinyStories"), ("TinyStories", "ROCStories"), ("CommonsenseQA", "CommonsenseQA"),
         ("CommonsenseQA", "SocialIQA"), ("MedMCQA", "MedMCQA"), ("MedMCQA", "ARC-Challenge"),
         ("CREAK", "CREAK"), ("CREAK", "FEVER")]
ATTR = {"UltraChat": "Length (ρ)", "GSM8K": "Steps (ρ)", "TinyStories": "Character",
        "CommonsenseQA": "MC answer", "MedMCQA": "Confidence", "CREAK": "Factuality"}
CHANCE = {"TinyStories": 0.25, "CommonsenseQA": 1 / 3, "MedMCQA": 0.5, "CREAK": 0.5}


def paper_vs_replication():
    b = pd.read_csv(R / "baseline_comparison.csv")
    fig, ax = plt.subplots(figsize=(4.2, 4.4), layout="constrained")
    ax.fill_between([0.2, 1.0], [0.15, 0.95], [0.25, 1.05], color=fs.PALETTE.accent_pale, lw=0, zorder=0)
    ax.plot([0.2, 1.0], [0.2, 1.0], color=fs.PALETTE.reference, lw=0.8, ls="--", zorder=1)
    for m, c, chat in BASE_MODELS:
        d = b[b.model == m]
        for cross, mk in ((False, "o"), (True, "^")):
            q = d[(d.train_dataset != d.test_dataset) == cross]
            ax.scatter(q.paper, q.replication_oracle, s=22, marker=mk, zorder=3,
                       facecolor=c if chat else "white", edgecolor=c, lw=1.1)
    o = b[(b.model == "Qwen2-7B") & (b.test_dataset == "SocialIQA")].iloc[0]
    ax.annotate("Qwen2-7B CSQA to SocialIQA\n(3-class task, Deviation 4)", (o.paper, o.replication_oracle),
                xytext=(0.64, 0.90), fontsize=fs.TYPE["annot"], color=fs.PALETTE.ink_soft,
                arrowprops=dict(arrowstyle="-", color=fs.PALETTE.reference, lw=0.6))
    ax.annotate("Llama-3-8B response length", (0.429, 0.688), xytext=(0.22, 0.88), fontsize=fs.TYPE["annot"], color=fs.PALETTE.ink_soft,
                    arrowprops=dict(arrowstyle="-", color=fs.PALETTE.reference, lw=0.6))
    ax.set_xlim(0.2, 1.0)
    ax.set_ylim(0.2, 1.0)
    ax.set_xlabel("Paper (digitised from Figs. 2–3)")
    ax.set_ylabel("Replication (oracle selection)")
    fs.clean_axes(ax, grid="both", spine="both")
    h = [Line2D([], [], ls="", marker="o", ms=5, mfc=c if chat else "white", mec=c, label=m) for m, c, chat in BASE_MODELS]
    h += [Line2D([], [], ls="", marker="o", ms=5, mfc=fs.PALETTE.ink_faint, mec=fs.PALETTE.ink_faint, label="in-dataset"),
          Line2D([], [], ls="", marker="^", ms=5, mfc=fs.PALETTE.ink_faint, mec=fs.PALETTE.ink_faint, label="cross-dataset")]
    fig.legend(handles=h, loc="outside lower center", ncol=3, frameon=False)
    fs.panel_title(ax, "48 Fig. 2–3 cells, 4 models", note="shaded band: ±0.05")
    return fig


def baseline_vs_extensions():
    s = pd.read_csv(R / "probe_summary.csv")
    s = s[s.metric.isin(["spearman", "f1"]) & (s.selection == "val_select")]
    v = s.set_index(["model", "train_dataset", "test_dataset"]).value
    fig, ax = plt.subplots(figsize=fs.figure_size(2, 0.85), layout="constrained")
    ys = list(range(len(CELLS)))[::-1]
    for y, (tr, te) in zip(ys, CELLS):
        if y % 4 in (0, 1):
            ax.axhspan(y - 0.5, y + 0.5, color=fs.PALETTE.canvas_alt, lw=0, zorder=0)
        base = [v[(k, tr, te)] for k in ("llama-3-8B-Instruct", "llama-3-8B", "Qwen2-7B-Instruct", "Qwen2-7B")]
        ax.plot([min(base), max(base)], [y, y], color=fs.PALETTE.reference, lw=3, alpha=0.35, solid_capstyle="round", zorder=1)
        ax.scatter(base, [y] * 4, s=12, color=fs.PALETTE.reference, zorder=2)
        ax.scatter([v[("Qwen3-8B-Instruct", tr, te)]], [y], s=26, color=fs.PALETTE.accent, zorder=3)
        ax.scatter([v[("Qwen3-8B-Base", tr, te)]], [y], s=26, facecolor="white", edgecolor=fs.PALETTE.accent, lw=1.1, zorder=3)
        ax.scatter([v[("gemma-4-12B-Instruct", tr, te)]], [y], s=30, marker="D", color=fs.PALETTE.ember, zorder=4)
        if tr in CHANCE:
            ax.plot([CHANCE[tr]] * 2, [y - 0.35, y + 0.35], color=fs.PALETTE.ink, lw=1.0, zorder=2)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"to {te}" if tr != te else f"{ATTR[tr]}: {tr}" for tr, te in CELLS])
    ax.set_xlim(0.15, 0.95)
    ax.set_xlabel("Validation-selected test score (Spearman ρ or macro F1, mean of 3 seeds)")
    fs.clean_axes(ax, grid="x", spine="x")
    h = [Line2D([], [], ls="", marker="o", ms=4, color=fs.PALETTE.reference, label="Baseline (Llama-3-8B, Qwen2-7B, ±Instruct)"),
         Line2D([], [], ls="", marker="o", ms=5, color=fs.PALETTE.accent, label="Qwen3-8B (chat)"),
         Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec=fs.PALETTE.accent, label="Qwen3-8B-Base"),
         Line2D([], [], ls="", marker="D", ms=5, color=fs.PALETTE.ember, label="Gemma-4-12B-it"),
         Line2D([], [], ls="", marker="|", ms=8, mew=1.0, color=fs.PALETTE.ink, label="chance")]
    fig.legend(handles=h, loc="outside lower center", ncol=3, frameon=False)
    fs.panel_title(ax, "Planning signals across families", note="in-dataset rows, each followed by its cross-dataset transfer")
    return fig


def main():
    fs.use_style()
    OUT.mkdir(parents=True, exist_ok=True)
    fs.finish(paper_vs_replication(), OUT / "paper_vs_replication")
    fs.finish(baseline_vs_extensions(), OUT / "baseline_vs_extensions")


if __name__ == "__main__":
    main()
