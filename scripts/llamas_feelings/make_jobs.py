"""Write probe job lists (dataset, layer, pooling, probe) per model.

t3   : the 36 Table 3 cells (exact layer/probe/pooling from the paper)
f1   : Figure 1 - SST-2, last-token, every layer, 6 cheaper probes (budget)
grid : search grid for oracle vs validation selection - every dataset, layer
       and pooling, logistic regression (budget-limited, see below)

Pass `full` as the second argument to drop the CPU budget limits (every layer
for Figure 1 and the grid, concat pooling for 8B), as used by the bf16 rerun.
"""

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAYERS = {"llama-3.2-1b-instruct": 16, "llama-3.2-3b-instruct": 28, "llama-3.1-8b-instruct": 32}
DS = {"sst2": "sst2", "imdb": "reduced_imdb", "rotten_tomatoes": "rotten_tomatoes", "emotion": "reduced_emotion"}
POOL = ["mean", "last-token", "max", "min", "concat-mean-max-min", "attention"]
PROBES = ["bilstm", "cnn", "decision-tree", "knn", "lightgbm", "linear-svm", "logistic-regression", "mlp",
          "naive-bayes-gaussian", "non-linear-svm", "random-forest", "xgboost"]


def main(out_dir: str, full: bool = False):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    targets = list(csv.DictReader(open(ROOT / "data/results/llamas-feelings/baseline_targets.csv")))
    for mk, n in LAYERS.items():
        sets = {"t3": set(), "f1": set(), "grid": set()}
        for t in targets:
            if t["target"] == "table3" and t["model_key"] == mk:
                sets["t3"].add((DS[t["dataset"]], int(t["layer"]), t["pooling"], t["probe"]))
        # compute budget (CPU, see report): Figure 1 uses 6 cheaper probes (no SVC/RF/XGB/LGBM/MLP/CNN);
        # the selection grid is logistic regression only; for 3B/8B it covers layers
        # 0,1,2,4,8,12,16,24 and Figure 1 uses even layers only.
        f1_probes = [p for p in PROBES if p not in ("non-linear-svm", "random-forest", "xgboost", "lightgbm", "mlp", "cnn")]
        grid_layers = list(range(n)) if (full or n == 16) else [0, 1, 2, 4, 8, 12, 16, 24]
        f1_layers = range(n) if (full or n == 16) else range(0, n, 2)
        for layer in f1_layers:
            for p in f1_probes:
                sets["f1"].add(("sst2", layer, "last-token", p))
        for layer in grid_layers:
            for ds in DS.values():
                for pool in POOL:
                    if n == 32 and pool == "concat-mean-max-min" and not full:
                        continue  # 8B: concat LR (12,288-dim) too slow on the CPU budget; Table 3 concat cells still run
                    sets["grid"].add((ds, layer, pool, "logistic-regression"))
        for name, s in sets.items():
            with open(out / f"{mk}__{name}.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["dataset", "layer", "pooling", "probe"])
                w.writerows(sorted(s))
            print(mk, name, len(s))


if __name__ == "__main__":
    main(sys.argv[1], full=len(sys.argv) > 2 and sys.argv[2] == "full")
