"""Model-free reference points for NumProbe's Fig 2/3 metrics on data/raw.jsonl (test split).

Scores two predictors of log2(a), log2(b) and log2(a+b) that use no hidden state at all, with the
upstream metric code's exact definitions (src/analysis.py):
  pearson  sklearn r_regression(P, Y, center=False)  -> uncentered correlation (cosine of P and Y)
  r2       sklearn r2_score(Y, P) on log2 targets
  accuracy |rint(2**P) - X| <= 0.01 X
  mse      mean((P - log2 X)^2)
Predictors (fit on the train split):
  constant      the train mean of log2 X
  digit_count   the train mean of log2 X within each digit count (2..10) -- i.e. a probe that only knows
                how many digits the operands have, which a, b and the token position already reveal
                (a and b always share the digit count in raw.jsonl).
The digit_count R^2 is the share of test log2 variance that lies between digit counts.

Usage: python trivial_baselines.py <raw.jsonl> <out.csv>
"""
import csv
import json
import sys
from collections import defaultdict

import numpy as np
from sklearn.feature_selection import r_regression
from sklearn.metrics import r2_score

rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
out = []


def metrics(Y, P):
    ly = np.log2(Y)
    return {
        "pearson_uncentered": r_regression(P.reshape(-1, 1), ly, center=False, force_finite=True).item(),
        "pearson_centered": float(np.corrcoef(P, ly)[0, 1]) if np.std(P) > 0 else float("nan"),
        "r2": float(r2_score(ly, P)),
        "accuracy": float(np.mean(np.abs(np.rint(np.exp2(P)).astype(np.int64) - Y) <= Y * 0.01)),
        "mse": float(np.mean((ly - P) ** 2)),
    }


for target, fn in [("a", lambda r: r["a"]), ("b", lambda r: r["b"]), ("golden", lambda r: r["golden"])]:
    tr = [r for r in rows if r["split"] == "train"]
    te = [r for r in rows if r["split"] == "test"]
    Ytr = np.array([fn(r) for r in tr], dtype=np.float64)
    Yte = np.array([fn(r) for r in te], dtype=np.int64)
    dte = np.array([r["num_digits"] for r in te])
    grp = defaultdict(list)
    for r, y in zip(tr, Ytr):
        grp[r["num_digits"]].append(np.log2(y))
    gmean = {d: float(np.mean(v)) for d, v in grp.items()}
    preds = {
        "constant": np.full(len(te), float(np.mean(np.log2(Ytr)))),
        "digit_count": np.array([gmean[d] for d in dte]),
    }
    for name, P in preds.items():
        for k, v in metrics(Yte, P).items():
            out.append(dict(target=target, predictor=name, metric=k, value=round(v, 6), n_test=len(te)))

with open(sys.argv[2], "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, list(out[0]))
    w.writeheader()
    w.writerows(out)
for r in out:
    print(r)
