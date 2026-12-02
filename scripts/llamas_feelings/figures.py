"""Figures for the LLaMAs Have Feelings Too replication (figures/llamas-feelings/)."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import figstyle as fs  # noqa: E402

R = ROOT / "data/results/llamas-feelings"
OUT = ROOT / "figures/llamas-feelings"
MODELS = [("llama-3.2-1b-instruct", "Llama 3.2 1B"), ("llama-3.2-3b-instruct", "Llama 3.2 3B"),
          ("llama-3.1-8b-instruct", "Llama 3.1 8B")]
DSN = {"sst2": "SST-2", "imdb": "IMDB", "rotten_tomatoes": "Rotten T.", "emotion": "Emotion"}


def paper_vs_replication():
    t = pd.read_csv(R / "table3_replication.csv")
    sel = pd.read_csv(R / "table3_selection.csv")
    fig, axes = plt.subplots(1, 2, figsize=fs.figure_size(2, 0.62), layout="constrained", width_ratios=[1, 1.5])
    ax = axes[0]
    ax.plot([0.5, 1.0], [0.5, 1.0], color=fs.PALETTE.reference, lw=0.8, ls="--", zorder=1)
    for (mk, name), c in zip(MODELS, fs.SERIES):
        d = t[t.model_key == mk]
        ax.scatter(d.paper_accuracy, d.replication_accuracy, s=14, color=c, label=name, zorder=2)
    ax.set_xlabel("Paper accuracy (Table 3 cell)")
    ax.set_ylabel("Replication accuracy (same cell)")
    ax.set_xlim(0.5, 1.0)
    ax.set_ylim(0.5, 1.0)
    fs.clean_axes(ax, grid="both", spine="both")
    fs.legend(ax, loc="upper left")
    fs.panel_title(ax, "Exact Table 3 cells (36)")

    ax = axes[1]
    labels, x = [], 0
    for mk, name in MODELS:
        for ds, dn in DSN.items():
            r = sel[(sel.model_key == mk) & (sel.dataset == ds)].iloc[0]
            ax.scatter([x], [r.paper_top1], marker="o", s=14, color=fs.STAGE_COLORS["paper"], zorder=3,
                       label="Paper top-1 (test-selected)" if x == 0 else None)
            ax.scatter([x], [r.oracle_test], marker="^", s=14, color=fs.STAGE_COLORS["replication"], zorder=3,
                       label="Ours, test-selected (oracle)" if x == 0 else None)
            ax.scatter([x], [r.valsel_test], marker="s", s=12, color=fs.PALETTE.steel, zorder=3,
                       label="Ours, validation-selected" if x == 0 else None)
            ax.scatter([x], [max(r.bow_tfidf, r.bow_count)], marker="x", s=14, color=fs.PALETTE.ember, zorder=3,
                       label="Bag-of-words LR" if x == 0 else None)
            labels.append(f"{name.split()[-1]} {dn}")
            x += 1
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90)
    ax.set_ylabel("Test accuracy")
    fs.clean_axes(ax, grid="y", spine="x", nbins=None)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=2, frameon=False)
    fs.panel_title(ax, "Best cell: selection regime")
    return fig


F1_PROBES = ["logistic-regression", "linear-svm", "bilstm", "naive-bayes-gaussian", "knn", "decision-tree"]
PAPER_F1 = {"llama-3.2-1b-instruct": (8, 0.94), "llama-3.2-3b-instruct": (13, 0.95), "llama-3.1-8b-instruct": (20, 0.95)}


def figure1():
    f = pd.read_csv(R / "figure1_replication.csv")
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.9), sharey=True)
    fig.subplots_adjust(left=0.10, right=0.99, top=0.88, bottom=0.36, wspace=0.12)
    colors = dict(zip(F1_PROBES, [fs.PALETTE.accent, fs.PALETTE.steel, fs.PALETTE.clay, fs.PALETTE.teal,
                                  fs.PALETTE.clay_soft, fs.PALETTE.reference]))
    for ax, (mk, name) in zip(axes, MODELS):
        d = f[f.model_key == mk]
        for p in F1_PROBES:
            q = d[d.probe == p].sort_values("layer")
            ax.plot(q.layer, q.test_accuracy, lw=1.0, color=colors[p], label=p)
        pl, pv = PAPER_F1[mk]
        ax.scatter([pl], [pv], marker="*", s=40, color=fs.PALETTE.ember, zorder=5,
                   label="paper Fig. 1 best (annotated)")
        ax.set_xlabel("Layer")
        ax.set_ylim(0.45, 1.0)
        fs.clean_axes(ax, grid="y", spine="x", nbins=4)
        ax.set_title(name, fontsize=9)
    axes[0].set_ylabel("Test accuracy")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=7)
    return fig


def main():
    fs.use_style()
    OUT.mkdir(parents=True, exist_ok=True)
    fs.finish(paper_vs_replication(), OUT / "paper_vs_replication")
    fs.finish(figure1(), OUT / "figure1_last_token_sst2")


if __name__ == "__main__":
    main()
