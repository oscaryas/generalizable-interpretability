"""Score upstream probe results (data/results/**/<seed>/*_results.json) for the ERP replication.

Upstream releases no metric/plot code, so scoring follows the paper's text:
  regression  -> Spearman / Pearson / Kendall between test predictions and real labels
  classification -> F1 (macro; the paper balances classes, so macro F1 ~ accuracy)
over every (probe hidden size, layer) cell, 3 seeds.

Two summaries per (model, task, train->test):
  oracle      : the (hidden, layer) cell with the best seed-mean test score (what the paper
                appears to report: "test scores for the best hyperparameters"; exploratory)
  val_select  : per seed, the cell with the best validation score from upstream (accuracy,
                or lowest MSE), its test score; mean +- sd over seeds (confirmatory)
For cross-dataset runs the validation split is the training dataset's.

Usage: python analyze_erp.py <results_root> <out_dir>
       results_root contains <model_key>/data/results/... (one upstream data dir per model)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr, spearmanr
from sklearn.metrics import f1_score

TEMPLATES = {
    "token_length": ("response_length", "regression"),
    "cot_reasoning": ("reasoning_steps", "regression"),
    "story_continuation": ("character_choice", "classification"),
    "multiple_choice_selection": ("multiple_choice_answer", "classification"),
    "multiple_choice": ("answer_confidence", "classification"),
    "truthfulness": ("factual_consistency", "classification"),
}
DS_PRETTY = {
    "ultrachat": "UltraChat", "alpaca_eval": "AlpacaEval", "gsm8k": "GSM8K", "MATH": "MATH",
    "TinyStories": "TinyStories", "ROCStories": "ROCStories", "commonsense_qa": "CommonsenseQA",
    "social_i_qa": "SocialIQA", "medmcqa": "MedMCQA", "ai2_arc-Challenge": "ARC-Challenge",
    "CREAK": "CREAK", "fever": "FEVER",
}
TRAIN_SETS = ["ultrachat", "gsm8k", "TinyStories", "commonsense_qa", "medmcqa", "CREAK"]
PREFIX = "augmented_balanced_"


def parse_path(p: Path, model: str):
    seed = int(p.parent.name)
    dsdir = p.parent.parent.name
    stem = p.name[len(PREFIX):-len(f"_{model}_results.json")]
    tmpl = stem
    train = next(t for t in TRAIN_SETS if dsdir == t or dsdir.startswith(t + "_"))
    test = train if dsdir == train else dsdir[len(train) + 1:]
    return seed, train, test, tmpl


def score_file(p: Path, model: str) -> list[dict]:
    seed, train, test, tmpl = parse_path(p, model)
    attr, ttype = TEMPLATES[tmpl]
    data = json.load(open(p))
    scores = data[0]["scores"]
    rows = data[1:]
    y = np.array([r["real_label"] for r in rows], dtype=float)
    out = []
    for hs, per_layer in scores.items():
        val = per_layer["val"]
        for layer in val:
            key = "pred_label_all" if layer == "all_layers" else f"pred_label_{layer}"
            preds = np.array([r["predictions"].get(hs, {}).get(key, np.nan) for r in rows], dtype=float)
            ok = ~np.isnan(preds)
            rec = dict(model=model, attribute=attr, task_type=ttype, train_dataset=DS_PRETTY[train],
                       test_dataset=DS_PRETTY[test], setting="in_dataset" if train == test else "cross_dataset",
                       seed=seed, hidden_size=int(hs), layer=layer, n_test=int(ok.sum()),
                       val_score=val[layer], upstream_test_score=per_layer["test"][layer])
            if ok.sum() < 3:
                continue
            if ttype == "regression":
                rec["spearman"] = spearmanr(preds[ok], y[ok]).statistic
                rec["pearson"] = pearsonr(preds[ok], y[ok]).statistic
                rec["kendall"] = kendalltau(preds[ok], y[ok]).statistic
            else:
                rec["f1"] = f1_score(y[ok].astype(int), preds[ok].astype(int), average="macro")
                rec["accuracy"] = float((y[ok] == preds[ok]).mean())
                rec["n_classes"] = int(len(np.unique(y[ok])))
            out.append(rec)
    return out


def use_in_dataset_val(long: pd.DataFrame) -> pd.DataFrame:
    """Cross-dataset runs re-use the in-dataset probe of the same (seed, hidden, layer), but the
    'val' score upstream records in those runs is computed on the shifted test-dataset split
    (for regression it then favours near-constant predictors: hidden 1, layer 0).  Selection
    must not look at the test distribution, so cross rows take the in-dataset run's val score
    of the identical probe; the upstream cross 'val' is kept as val_score_cross_upstream."""
    k = ["model", "train_dataset", "seed", "hidden_size", "layer"]
    ind = long[long.setting == "in_dataset"].set_index(k)["val_score"]
    cross = long.setting == "cross_dataset"
    long = long.copy()
    long["val_score_cross_upstream"] = np.where(cross, long["val_score"], np.nan)
    idx = pd.MultiIndex.from_frame(long.loc[cross, k])
    long.loc[cross, "val_score"] = ind.reindex(idx).to_numpy()
    missing = int(long.loc[cross, "val_score"].isna().sum())
    if missing:
        print(f"WARNING: {missing} cross-dataset cells without an in-dataset val score", file=sys.stderr)
    return long


def summarize(long: pd.DataFrame) -> pd.DataFrame:
    res = []
    keys = ["model", "attribute", "task_type", "train_dataset", "test_dataset", "setting"]
    for k, g in long.groupby(keys):
        ttype = k[2]
        metrics = ["spearman", "pearson", "kendall"] if ttype == "regression" else ["f1", "accuracy"]
        primary = metrics[0]
        # oracle: best seed-mean test cell
        cell = g.groupby(["hidden_size", "layer"])[metrics].agg(["mean", "std"])
        best = cell[(primary, "mean")].idxmax()
        # val-selected per seed (upstream val score: accuracy up, MSE down)
        sel = []
        for seed, gs in g.groupby("seed"):
            i = gs["val_score"].idxmin() if ttype == "regression" else gs["val_score"].idxmax()
            sel.append(gs.loc[i])
        sel = pd.DataFrame(sel)
        for m in metrics:
            base = dict(zip(keys, k), metric=m, n_seeds=g["seed"].nunique())
            res.append({**base, "selection": "oracle_test", "value": cell.loc[best, (m, "mean")],
                        "sd": cell.loc[best, (m, "std")], "hidden_size": best[0], "layer": best[1]})
            res.append({**base, "selection": "val_select", "value": sel[m].mean(), "sd": sel[m].std(),
                        "hidden_size": ";".join(map(str, sel["hidden_size"])), "layer": ";".join(map(str, sel["layer"]))})
    return pd.DataFrame(res)


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    recs = []
    for mdir in sorted(p for p in root.iterdir() if p.is_dir()):
        model = mdir.name
        for p in sorted((mdir / "data/results").rglob(f"*_{model}_results.json")):
            if "ablation" in p.parts or "cross" in p.parts:
                continue
            recs += score_file(p, model)
            print(f"scored {p.relative_to(root)}", file=sys.stderr)
    long = pd.DataFrame(recs)
    long = use_in_dataset_val(long)
    long.to_csv(out / "probe_cells_long.csv.gz", index=False)
    summ = summarize(long)
    summ.to_csv(out / "summary.csv", index=False)
    print(summ.to_string())


if __name__ == "__main__":
    main()
