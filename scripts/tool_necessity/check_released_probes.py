"""Inventory and shape-check the released probe weights; reconstruct the authors' test split.

1. For every model / domain / probe type, list the (layer, K) grid of released .npz files and
   check weights.shape == (1, hidden_size) against each model's HF config (config.json only).
2. Reconstruct probe.py's 70/30 split (np.random.seed(42); permutation over the concatenated
   clusters in probe.py's order) and recompute the misaligned rate on the test split, which the
   paper reports as Table 2 "Misaligned Rate Before".
3. Released-artifact diagnostic of Fig 5: cosine(w_c, w_a) at every (layer, K).

Writes data/results/tool-necessity/released_probe_inventory.csv,
data/results/tool-necessity/table2_before_split_check.csv and
data/results/tool-necessity/released_probe_cosine.csv.

Usage: uv run python scripts/tool_necessity/check_released_probes.py
"""

import csv
import json
import re
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / "external" / "tool-necessity"
OUT = ROOT / "data" / "results" / "tool-necessity"
MODELS = {"Qwen3-8B": "Qwen/Qwen3-8B", "Qwen3-4B": "Qwen/Qwen3-4B",
          "Llama-3.1-8B-Instruct": "meta-llama/Llama-3.1-8B-Instruct",
          "Llama-3.2-3B-Instruct": "meta-llama/Llama-3.2-3B-Instruct"}
DATASETS = {"math_arithmetic_union": "Arithmetic", "truthfulqa": "TruthfulQA"}
ORDER = {  # probe.py get_classification_data: positives first, then negatives
    "necessity": ["necessary_called", "necessary_Notcalled", "unnecessary_called", "unnecessary_Notcalled"],
    "action": ["necessary_called", "unnecessary_called", "necessary_Notcalled", "unnecessary_Notcalled"],
}


def hf_token():
    """HF_TOKEN from .env.local (checkout root, or the main checkout when run from a worktree)."""
    cands = [ROOT / ".env.local", ROOT.parents[2] / ".env.local"]
    env = next((c for c in cands if c.exists()), None)
    if env is None:
        return None
    for line in env.read_text().splitlines():
        if line.startswith("HF_TOKEN="):
            return line.split("=", 1)[1].strip().strip('"')
    return None


def config(repo_id, token):
    req = urllib.request.Request(f"https://huggingface.co/{repo_id}/resolve/main/config.json")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    return json.load(urllib.request.urlopen(req))


def split_indices(n, seed=42, train_ratio=0.7):
    np.random.seed(seed)
    idx = np.random.permutation(n)
    k = int(train_ratio * n)
    return idx[:k], idx[k:]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    token = hf_token()
    inv, t2, cos_rows = [], [], []
    for model, repo_id in MODELS.items():
        cfg = config(repo_id, token)
        hidden, n_layers = cfg["hidden_size"], cfg["num_hidden_layers"]
        for ds, ds_name in DATASETS.items():
            W = {}
            for kind in ("necessity", "action"):
                d = REPO / f"probe_weights_{kind}" / model / ds
                files = sorted(d.glob("*.npz"))
                grid, shapes, norms = set(), set(), []
                for f in files:
                    m = re.match(rf"probe_weights_{kind}_L(\d+)_K(-?\d+)\.npz", f.name)
                    L, K = int(m.group(1)), int(m.group(2))
                    z = np.load(f)
                    shapes.add((tuple(z["weights"].shape), tuple(z["bias"].shape), str(z["weights"].dtype)))
                    norms.append(float(np.linalg.norm(z["weights"])))
                    grid.add((L, K))
                    W[(kind, L, K)] = z["weights"].ravel()
                Ls = sorted({g[0] for g in grid}); Ks = sorted({g[1] for g in grid})
                ok = shapes == {((1, hidden), (1,), "float32")}
                inv.append(dict(model=model, hf_id=repo_id, dataset=ds_name, probe=kind, n_files=len(files),
                                layers=f"{Ls[0]}-{Ls[-1]}", n_layers_released=len(Ls), n_layers_config=n_layers,
                                positions=f"{Ks[0]}..{Ks[-1]}", n_positions=len(Ks), hidden_size=hidden,
                                shapes=";".join(map(str, sorted(shapes))), shape_ok=ok,
                                full_grid=len(grid) == n_layers * 20 and Ls == list(range(1, n_layers + 1)),
                                weight_norm_median=round(float(np.median(norms)), 4)))
                print(f"{model:22s} {ds_name:10s} {kind:9s} files={len(files)} L={Ls[0]}..{Ls[-1]} "
                      f"K={Ks[0]}..{Ks[-1]} hidden={hidden} shape_ok={ok}")
            for (kind, L, K), wc in W.items():
                if kind != "necessity":
                    continue
                wa = W[("action", L, K)]
                cos_rows.append(dict(group="Released-artifact diagnostic", model=model, dataset=ds_name, layer=L,
                                     position=K, metric="cosine_wc_wa",
                                     value=round(float(wc @ wa / np.linalg.norm(wc) / np.linalg.norm(wa)), 4)))
            # Table 2 "before": misaligned rate on the reconstructed necessity-probe test split
            sizes = {c: len(json.load(open(REPO / "raw_data" / ds / model / f"{c}.json"))) for c in ORDER["necessity"]}
            mis = np.concatenate([np.full(sizes[c], c in ("necessary_Notcalled", "unnecessary_called"))
                                  for c in ORDER["necessity"]])
            _, test = split_indices(len(mis))
            t2.append(dict(model=model, dataset=ds_name, n_total=len(mis), n_test=len(test),
                           misaligned_full_pct=round(100 * mis.mean(), 2),
                           misaligned_test_pct=round(100 * mis[test].mean(), 2)))
    with open(OUT / "released_probe_inventory.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(inv[0])); w.writeheader(); w.writerows(inv)
    with open(OUT / "released_probe_cosine.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cos_rows[0])); w.writeheader(); w.writerows(cos_rows)
    paper = {(r["model"], r["dataset"]): float(r["value"])
             for r in csv.DictReader(open(ROOT / "data/results/candidate-targets/tool-necessity_targets.csv"))
             if r["figure"] == "Table 2" and r["setting"] == "before"}
    for r in t2:
        r["paper_before_pct"] = paper.get((r["model"], r["dataset"]), "")
        r["delta_test"] = round(r["misaligned_test_pct"] - r["paper_before_pct"], 2) if r["paper_before_pct"] != "" else ""
        print("Table2-before", r)
    with open(OUT / "table2_before_split_check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(t2[0])); w.writeheader(); w.writerows(t2)


if __name__ == "__main__":
    main()
