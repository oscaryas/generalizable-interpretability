"""Build the result tables for the LLaMAs Have Feelings Too replication.

Inputs (data/results/llamas-feelings/):
  baseline_targets.csv          published Table 3 / Figure 1 values
  probe_cells.csv               one row per fitted (model, dataset, layer, pooling, probe) cell
  bow_control.csv               TF-IDF / count LR control
Outputs:
  table3_replication.csv        paper vs replication for the 36 exact Table 3 cells
  table3_selection.csv          per model x dataset: paper top-1, oracle (test-selected) and
                                validation-selected results inside the linear search grid
  figure1_replication.csv       SST-2 last-token accuracy per layer x probe
"""

from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[2] / "data/results/llamas-feelings"
DS = {"sst2": "sst2", "imdb": "reduced_imdb", "rotten_tomatoes": "rotten_tomatoes", "emotion": "reduced_emotion"}
DS_INV = {v: k for k, v in DS.items()}
MODELS = ["llama-3.2-1b-instruct", "llama-3.2-3b-instruct", "llama-3.1-8b-instruct"]
GRID_LAYERS = {"llama-3.2-1b-instruct": list(range(16)), "llama-3.2-3b-instruct": [0, 1, 2, 4, 8, 12, 16, 24],
               "llama-3.1-8b-instruct": [0, 1, 2, 4, 8, 12, 16, 24]}
_P6 = ["mean", "last-token", "max", "min", "concat-mean-max-min", "attention"]
GRID_POOL = {"llama-3.2-1b-instruct": _P6, "llama-3.2-3b-instruct": _P6,
             "llama-3.1-8b-instruct": [p for p in _P6 if p != "concat-mean-max-min"]}
LINEAR = ("logistic-regression",)  # selection grid probe (see make_jobs.py)


def main():
    tg = pd.read_csv(R / "baseline_targets.csv")
    cells = pd.read_csv(R / "probe_cells.csv")
    cells = cells[cells["error"].isna()].copy()
    cells["dataset"] = cells["dataset"].map(DS_INV)
    key = ["model_key", "dataset", "layer", "pooling", "probe"]
    cells = cells.drop_duplicates(key, keep="last")

    # 1. exact Table 3 cells
    t3 = tg[tg.target == "table3"].copy()
    t3["layer"] = t3["layer"].astype(int)
    m = t3.merge(cells[key + ["test_accuracy", "val_accuracy", "best_params"]], on=key, how="left")
    m = m.rename(columns={"value": "paper_accuracy", "test_accuracy": "replication_accuracy",
                          "val_accuracy": "replication_val_accuracy"})
    m["delta"] = m["replication_accuracy"] - m["paper_accuracy"]
    m["comparability"] = ("reduced: regenerated features via modified execution path (upstream code at pinned commit; extraction batch 128/96/16 vs 32, activations within 0.005 of batch-32; fp16 T4; 8B disk offload + --fast pooling; per-job reseeding in fork pool vs unseeded spawned workers; pinned deps); IMDB 6,250/6,250 as released")
    m[["model_key", "dataset", "row", "layer", "probe", "pooling", "paper_accuracy", "replication_accuracy",
       "delta", "replication_val_accuracy", "best_params", "comparability"]].to_csv(R / "table3_replication.csv", index=False)

    # 2. selection inside the linear grid (all layers x 6 poolings x {LR, linear SVM})
    rows = []
    bow = pd.read_csv(R / "bow_control.csv")
    for mk in MODELS:
        for ds in DS:
            g = cells[(cells.model_key == mk) & (cells.dataset == ds) & cells.probe.isin(LINEAR)]
            g = g[g.layer.isin(GRID_LAYERS[mk]) & g.pooling.isin(GRID_POOL[mk])]  # fixed search space only
            p1 = t3[(t3.model_key == mk) & (t3.dataset == ds) & (t3.row == "1")].iloc[0]
            plt_ = t3[(t3.model_key == mk) & (t3.dataset == ds) & (t3.row == "3")].iloc[0]
            b = bow[bow.dataset == DS[ds]].set_index("variant")
            base = dict(model_key=mk, dataset=ds, grid_cells=len(g),
                        paper_top1=p1.value, paper_top1_cell=f"L{p1.layer} {p1.probe} {p1.pooling}",
                        paper_best_last_token=plt_.value, paper_best_last_token_cell=f"L{plt_.layer} {plt_.probe}",
                        bow_tfidf=b.loc["tfidf-1-2gram-lr", "test_accuracy"],
                        bow_count=b.loc["count-unigram-lr", "test_accuracy"])
            if len(g):
                o = g.sort_values(["test_accuracy", "layer"], ascending=[False, True]).iloc[0]
                v = g.sort_values(["val_accuracy", "layer"], ascending=[False, True]).iloc[0]
                base.update(oracle_test=o.test_accuracy, oracle_cell=f"L{o.layer} {o.probe} {o.pooling}",
                            valsel_test=v.test_accuracy, valsel_val=v.val_accuracy,
                            valsel_cell=f"L{v.layer} {v.probe} {v.pooling}")
                gl = g[g.pooling == "last-token"]
                if len(gl):
                    ol = gl.sort_values(["test_accuracy", "layer"], ascending=[False, True]).iloc[0]
                    vl = gl.sort_values(["val_accuracy", "layer"], ascending=[False, True]).iloc[0]
                    base.update(oracle_last_token_test=ol.test_accuracy, oracle_last_token_cell=f"L{ol.layer} {ol.probe}",
                                valsel_last_token_test=vl.test_accuracy, valsel_last_token_cell=f"L{vl.layer} {vl.probe}")
            rows.append(base)
    sel = pd.DataFrame(rows)
    for c in ("oracle_test", "valsel_test", "valsel_val", "oracle_last_token_test", "valsel_last_token_test"):
        if c not in sel:
            sel[c] = float("nan")
    sel["oracle_minus_paper"] = sel.get("oracle_test") - sel["paper_top1"]
    sel["valsel_minus_paper"] = sel.get("valsel_test") - sel["paper_top1"]
    sel["valsel_minus_bow_best"] = sel.get("valsel_test") - sel[["bow_tfidf", "bow_count"]].max(axis=1)
    sel.to_csv(R / "table3_selection.csv", index=False)

    # 3. Figure 1 curves
    f1 = cells[(cells.dataset == "sst2") & (cells.pooling == "last-token")]
    f1[["model_key", "layer", "probe", "test_accuracy", "val_accuracy"]].sort_values(
        ["model_key", "probe", "layer"]).to_csv(R / "figure1_replication.csv", index=False)

    pd.set_option("display.width", 250)
    print(m[["model_key", "dataset", "row", "layer", "probe", "pooling", "paper_accuracy", "replication_accuracy", "delta"]])
    print("mean |delta|", m.delta.abs().mean(), "max", m.delta.abs().max())
    print(sel.drop(columns=[c for c in sel.columns if c.endswith("_cell")]).round(4))


if __name__ == "__main__":
    main()
