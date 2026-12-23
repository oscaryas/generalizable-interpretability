"""Export the upstream ridge probes at the Fig 2 sites as torch nn.Linear(hidden, 1) state dicts (spec §2.7).

Upstream prober.py pickles, per layer and target, a list of sklearn Ridge models, one per probe position
(positions = range(a_last, b_first) + range(b_last, last+1)). Fig 2 uses position index 0 (<n1>) for a,
index b_first - a_last (<n2>) for b, and the final index (last token) for predicted (o) and golden.
Each Ridge is linear in the raw hidden state (fit_intercept, no scaling), so weight = coef_, bias = intercept_.

Usage: python export_probes.py <emb_dir> <model_dir>/ridge <figures_dir>/ridge <out_dir> <num_layers> <model_id> <revision> <commit>
"""
import hashlib
import json
import os
import pickle
import sys

import numpy as np
import torch

emb, mdir, fdir, out, L, model_id, rev, commit = sys.argv[1:9]
L = int(L)
sp = json.loads(open(os.path.join(emb, "train_processed.data")).readline())["special_positions"]
n_pos = (sp[2] - sp[1]) + (sp[4] + 1 - sp[3])
SITE = {"a": ("n1", 0), "b": ("n2", sp[2] - sp[1]), "predicted": ("last", n_pos - 1), "golden": ("last", n_pos - 1)}
os.makedirs(out, exist_ok=True)

for tgt, (site, j) in SITE.items():
    res = None
    rp = os.path.join(fdir, tgt, "results.json")
    if os.path.exists(rp):
        res = json.load(open(rp))
    for l in range(L):
        models = pickle.load(open(os.path.join(mdir, f"layer_{l}_prober_for_{tgt}.bin"), "rb"))
        assert len(models) == n_pos, (len(models), n_pos)
        m = models[j]
        lin = torch.nn.Linear(m.coef_.shape[-1], 1)
        with torch.no_grad():
            lin.weight.copy_(torch.from_numpy(np.asarray(m.coef_, dtype=np.float64).reshape(1, -1)).float())
            lin.bias.copy_(torch.tensor([float(m.intercept_)]))
        name = f"ridge_{tgt}_{site}_layer_{l + 1:02d}"
        p = os.path.join(out, name + ".pth")
        torch.save(lin.state_dict(), p)
        test = None
        if res is not None:
            i = [k for k in range(len(res["layer"])) if res["layer"][k] == l and res["position"][k] == j][0]
            test = {k: res[k][i] for k in ["pearson", "r2", "accuracy", "mse"]}
        json.dump({"model_id": model_id, "revision": rev, "probe": "sklearn Ridge(alpha=0.1) on log2(target), "
                   "exported as nn.Linear(hidden, 1) (float32 copy of the float64 coefficients)",
                   "target": tgt, "input_cache": f"cache/raw__<split>__{site}/layer_{l + 1:02d}.npy",
                   "layer": l + 1, "upstream_layer_index": l, "token_position": site,
                   "fit": "train split of data/raw.jsonl (7200 rows; for predicted only rows with a parseable answer, predicted != 0)",
                   "test_metrics_upstream_definitions": test, "source": "public",
                   "upstream": "https://github.com/solitaryzero/NumProbe", "commit": commit, "seed": None,
                   "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest()},
                  open(os.path.join(out, name + ".json"), "w"), indent=1)
print("exported", 4 * L, "probes to", out)
