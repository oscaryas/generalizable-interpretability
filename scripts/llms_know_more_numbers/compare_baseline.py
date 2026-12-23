"""Paper vs. replication for Table 1 and Fig 4; writes the replication CSVs and the figure.

Inputs (data/results/llms-know-more-numbers/):
  paper_targets.csv                       Table 1 cells (exact) and Fig 4 points (digitized)
  baseline_run/table1_replication_raw.csv  table1_from_results.py output (all models)
  baseline_run/fig4_replication_raw.csv    per-layer val/test accuracy
Outputs:
  table1_replication.csv   one row per Table 1 cell and layer rule: paper, replication, delta (pp)
  fig4_replication.csv     one row per model x layer: paper (digitized), replication val acc, delta (pp)
  figures/llms-know-more-numbers/paper_vs_replication.{png,pdf}
Usage: uv run python scripts/llms_know_more_numbers/compare_baseline.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import figstyle as fs  # noqa: E402

D = ROOT / "data/results/llms-know-more-numbers"
OUT = ROOT / "figures/llms-know-more-numbers"
PAPER_NAME = {"Llama-2-7b-hf": "Llama-2-7b", "OLMo-2-1124-7B-Instruct": "OLMo-2-1124-7B"}
ORDER = ["DeepSeek-R1-Distill-Llama-8B", "DeepSeek-R1-Distill-Qwen-7B", "Llama-2-7b-hf", "Llama-3.1-8B-Instruct",
         "Mistral-7B-v0.1", "OLMo-2-1124-7B-Instruct", "Qwen3-8B"]
RULES = {"test_at_best_val": "test acc at val-selected layer (primary)", "test_max": "max test acc over layers (oracle)",
         "test_last": "test acc at last layer"}


def main():
    p = pd.read_csv(D / "paper_targets.csv")
    raw = pd.read_csv(D / "baseline_run/table1_replication_raw.csv").set_index("model")
    t1 = p[p.figure == "Table 1"].set_index(["model", "metric"]).value
    rows = []
    for m in list(ORDER) + [x for x in raw.index if x not in ORDER]:
        if m not in raw.index:
            continue
        r = raw.loc[m]
        pm = PAPER_NAME.get(m, m)
        diag = m not in ORDER
        pv = t1.get((pm, "verbalization_acc_pct")) if not diag else None
        rows.append(dict(model=m, paper_model=pm if not diag else "", cell="verbalization_acc_pct", rule="one-shot, test",
                         layer="", paper=pv, replication=round(100 * r.verbalization_acc, 2),
                         delta_pp=round(100 * r.verbalization_acc - pv, 2) if pv is not None else None,
                         group="Diagnostic" if diag else "Baseline"))
        pp = t1.get((pm, "probing_acc_pct")) if not diag else None
        layer = {"test_at_best_val": r.best_val_layer, "test_max": r.test_max_layer, "test_last": r.num_layers - 1}
        for k, desc in RULES.items():
            rows.append(dict(model=m, paper_model=pm if not diag else "", cell="probing_acc_pct", rule=desc,
                             layer=int(layer[k]), paper=pp, replication=round(100 * r[k], 2),
                             delta_pp=round(100 * r[k] - pp, 2) if pp is not None else None,
                             group="Diagnostic" if diag else "Baseline"))
    t = pd.DataFrame(rows)
    meta = ("model revision: see baseline_run/model_revisions.txt; data: int_sci_compare seed 0 (1,600 test rows); "
            "feature: last prompt token, hidden_states[layer+1], fp16; probe: upstream train_probe.py LogisticRegression C=1")
    t["provenance"] = meta
    t.to_csv(D / "table1_replication.csv", index=False)

    f4 = pd.read_csv(D / "baseline_run/fig4_replication_raw.csv")
    fp = p[p.figure == "Fig 4"].drop(columns="paper").rename(columns={"x": "layer", "value": "paper"})[["model", "layer", "paper"]]
    fp["layer"] = fp.layer.astype(int)
    f = f4.merge(fp, on=["model", "layer"], how="left")
    f["paper_pct"] = (100 * f.paper).round(2)
    f["replication_val_pct"] = (100 * f.val_acc).round(2)
    f["replication_test_pct"] = (100 * f.test_acc).round(2)
    f["delta_pp"] = (f.replication_val_pct - f.paper_pct).round(2)
    f = f[["model", "layer", "depth", "paper_pct", "replication_val_pct", "replication_test_pct", "delta_pp"]]
    f.to_csv(D / "fig4_replication.csv", index=False)

    # ---- figure: (a) Table 1 dumbbells, (b) Fig 4 val curves per model
    fs.use_style()
    fig = plt.figure(figsize=fs.figure_size(2, 0.95), layout="constrained")
    gs = fig.add_gridspec(3, 4, height_ratios=[1.5, 1, 1])
    ax = fig.add_subplot(gs[0, :])
    base = t[t.group == "Baseline"]
    for i, m in enumerate(ORDER):
        b = base[base.model == m]
        v = b[b.cell == "verbalization_acc_pct"].iloc[0]
        q = b[(b.cell == "probing_acc_pct") & (b.rule == RULES["test_at_best_val"])].iloc[0]
        y = len(ORDER) - 1 - i
        for row, yy in ((v, y - 0.15), (q, y + 0.15)):
            ax.plot([row.paper, row.replication], [yy, yy], color=fs.PALETTE.rule, lw=1.2, zorder=1)
            ax.scatter(row.paper, yy, s=16, color=fs.STAGE_COLORS["paper"], zorder=3)
            ax.scatter(row.replication, yy, s=16, color=fs.STAGE_COLORS["replication"], zorder=3)
    ax.set_yticks(range(len(ORDER)), ORDER[::-1])
    ax.set_xlim(45, 101)
    ax.set_xlabel("Test accuracy (%): verbalized (left), probe at val-selected layer (right)")
    fs.clean_axes(ax, grid="x", spine="x", nbins=None)
    fs.reference_line(ax, 50, label="chance", horizontal=False, label_x=0.06)
    fs.panel_title(ax, "Table 1", note="grey = paper, green = replication")
    for j, m in enumerate(ORDER):
        _curve(fig.add_subplot(gs[1 + j // 4, j % 4]), f, m)
    lg = fig.add_subplot(gs[2, 3]); lg.axis("off")
    lg.legend(handles=[plt.Line2D([], [], color=fs.STAGE_COLORS["paper"], lw=1.2, label="paper Fig 4 (digitized)"),
                       plt.Line2D([], [], color=fs.STAGE_COLORS["replication"], lw=1.2, label="replication (val)")],
              loc="center", frameon=False)
    fs.save(fig, OUT / "paper_vs_replication")


def _curve(a, f, m):
    d = f[f.model == m]
    a.plot(d.layer, d.paper_pct, color=fs.STAGE_COLORS["paper"], lw=1.1)
    a.plot(d.layer, d.replication_val_pct, color=fs.STAGE_COLORS["replication"], lw=1.1)
    a.set_ylim(48, 101)
    fs.clean_axes(a, grid="y", spine="x", nbins=3)
    a.set_title(m.replace("DeepSeek-R1-Distill-", "R1-").replace("OLMo-2-1124-7B-Instruct", "OLMo-2-7B-Inst.").replace("-Instruct", "-Inst."), fontsize=fs.TYPE["annot"], loc="left")


if __name__ == "__main__":
    main()
