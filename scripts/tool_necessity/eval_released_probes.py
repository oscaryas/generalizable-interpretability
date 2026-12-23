"""Score probe weights (.npz with 'weights' [1,d] and 'bias' [1]) on re-extracted cluster tensors,
using probe.py's own test split (np.random.seed(seed); permutation over the clusters concatenated in
probe.py's order; last 30% = test) and probe.py's decision rule (sigmoid > 0.5) and MCC.

With the authors' released weights this is the "released checkpoint compatibility" check for Fig 3/4:
it needs only our re-extracted features, not our own probe fits.

Run from inside a copy of the upstream repo (needs ./clusters/ and the weights dir).
Usage: python eval_released_probes.py --model Qwen3-8B --data_name truthfulqa --kind necessity \
           --weights_dir probe_weights_necessity --out released_mcc.csv
"""

import argparse
import csv
import os
import re
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from probe import compute_mcc, get_classification_data  # noqa: E402  (upstream functions, unchanged)

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--data_name", required=True)
ap.add_argument("--kind", choices=["necessity", "action"], required=True)
ap.add_argument("--weights_dir", required=True)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--train_ratio", type=float, default=0.7)
ap.add_argument("--out", required=True)
args = ap.parse_args()

wdir = os.path.join(args.weights_dir, args.model, args.data_name)
rows = []
for f in sorted(os.listdir(wdir)):
    m = re.match(rf"probe_weights_{args.kind}_L(\d+)_(K-?\d+)\.npz$", f)
    if not m:
        continue
    layer, kpos = int(m.group(1)), m.group(2)
    X, y, misaligned, _ = get_classification_data(args.model, args.data_name, layer, kpos, args.kind)
    n = len(X)
    np.random.seed(args.seed)
    idx = np.random.permutation(n)
    test = idx[int(args.train_ratio * n):]
    z = np.load(os.path.join(wdir, f))
    logits = X[test].astype(np.float32) @ z["weights"].astype(np.float32).T + z["bias"].astype(np.float32)
    probs = torch.sigmoid(torch.from_numpy(logits)).numpy().ravel()
    preds = (probs > 0.5).astype(int)
    yt = y[test]
    rows.append(dict(model=args.model, data_name=args.data_name, probe=args.kind, layer=layer,
                     position=int(kpos[1:]), n_test=len(test), test_pos=int(yt.sum()),
                     mcc=round(float(compute_mcc(yt, preds)), 4), acc=round(float((preds == yt).mean()), 4),
                     misaligned_test=int(misaligned[test].sum())))
with open(args.out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"{len(rows)} probes scored -> {args.out}; mean MCC {np.mean([r['mcc'] for r in rows]):.4f}")
