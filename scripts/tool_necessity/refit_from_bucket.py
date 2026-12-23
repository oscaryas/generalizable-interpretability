"""Refit necessity probes on a bucket cache slice with the upstream train_linear_probe(), with and without
pos_weight and several torch seeds, and compare with the released probe on the same seed-42 test split.

Usage (smoke venv): <venv>/bin/python scripts/tool_necessity/refit_from_bucket.py <cache_dir e.g. .../truthfulqa__K-5> \
    <Model> <data_name> <K> [layers comma-separated]
"""

import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "external" / "tool-necessity"))
from probe import compute_mcc, train_linear_probe  # noqa: E402

cache, model, dn, K = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
layers = [int(x) for x in sys.argv[5].split(",")] if len(sys.argv) > 5 else None
idx = np.load(cache / "index.npz")
y = idx["necessity"].astype(float)
n = len(y)
np.random.seed(42); perm = np.random.permutation(n); tr, te = perm[: int(0.7 * n)], perm[int(0.7 * n):]
for f in sorted(cache.glob("layer_*.npy")):
    L = int(f.stem.split("_")[1])
    if layers and L not in layers:
        continue
    X = np.load(f).astype(np.float32)
    z = np.load(ROOT / f"external/tool-necessity/probe_weights_necessity/{model}/{dn}/probe_weights_necessity_L{L}_K{K}.npz")
    rel = compute_mcc(y[te], ((X[te] @ z["weights"].T + z["bias"]).ravel() > 0).astype(int))
    out = {}
    for pw_name in ("pos_weight", "unweighted"):
        pw = float((y[tr] == 0).sum() / (y[tr] == 1).sum()) if pw_name == "pos_weight" else None
        ms = []
        for s in range(3):
            torch.manual_seed(s)
            probe, _ = train_linear_probe(X[tr], y[tr], num_epochs=100, learning_rate=0.01, device="cpu",
                                          weight_decay=0.01, pos_weight=pw)
            with torch.no_grad():
                lg = probe(torch.from_numpy(X[te])).numpy().ravel()
            ms.append(compute_mcc(y[te], (lg > 0).astype(int)))
        out[pw_name] = ms
    print(f"L{L:2d} K{K}: released {rel:.3f} | pos_weight {np.round(out['pos_weight'], 3)} | unweighted {np.round(out['unweighted'], 3)}", flush=True)
