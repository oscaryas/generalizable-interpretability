"""Cell-by-cell comparison of the replication with the paper's Fig 2/3 values.

Usage: python compare.py <paper_targets.csv> <out_cells.csv> <out_summary.csv> <rows.csv> [<rows.csv> ...]
  rows.csv: fig2_rows.py output (one per model). Paper model names: Llama-2-7B, Llama-2-13B, Mistral-7B.
"""
import sys

import numpy as np
import pandas as pd

NAME = {"meta-llama/Llama-2-7b-hf": "Llama-2-7B", "meta-llama/Llama-2-13b-hf": "Llama-2-13B",
        "mistralai/Mistral-7B-v0.1": "Mistral-7B"}
paper = pd.read_csv(sys.argv[1])
paper["target"] = paper.setting.str.extract(r"target (\w+);")[0]
paper = paper.drop(columns="paper").rename(columns={"x": "layer", "value": "paper"})[["figure", "model", "target", "metric", "layer", "paper"]]
ours = pd.concat([pd.read_csv(p) for p in sys.argv[4:]])
ours["model"] = ours.model.map(NAME)
ours = ours.rename(columns={"value": "replication"})[["model", "target", "metric", "layer", "replication"]]
cells = paper.merge(ours, on=["model", "target", "metric", "layer"], how="inner")
cells["delta"] = cells.replication - cells.paper
cells["abs_delta"] = cells.delta.abs()
cells["log10_ratio"] = np.where(cells.metric == "mse", np.log10(cells.replication / cells.paper), np.nan)
cells.to_csv(sys.argv[2], index=False)

g = cells.groupby(["figure", "model", "target", "metric"])
summ = g.agg(n=("delta", "size"), paper_mean=("paper", "mean"), repl_mean=("replication", "mean"),
             mean_abs_delta=("abs_delta", "mean"), max_abs_delta=("abs_delta", "max"),
             max_abs_log10_ratio=("log10_ratio", lambda s: s.abs().max()))
summ["worst_layer"] = g.apply(lambda d: int(d.loc[d.abs_delta.idxmax(), "layer"]))
summ["paper_best_layer"] = g.apply(lambda d: int(d.loc[(d.paper.idxmin() if d.name[3] == "mse" else d.paper.idxmax()), "layer"]))
summ["repl_best_layer"] = g.apply(lambda d: int(d.loc[(d.replication.idxmin() if d.name[3] == "mse" else d.replication.idxmax()), "layer"]))
summ.round(5).to_csv(sys.argv[3])
pd.set_option("display.width", 220)
print(summ.round(4).to_string())
