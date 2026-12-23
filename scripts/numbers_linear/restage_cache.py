"""Restage upstream get_embeds.py output into the bucket layout of spec.md §2.7, keeping only the three
Fig 2 feature sites, so the full-sequence dump (~136 GB per 7B model in fp32) need not be uploaded.

Input  <emb_dir>/{split}_layer_{k}.embeds  (k = 0..L, k = hidden_states index, 0 = embeddings; one
       np.save'd (seq_len, hidden) float32 array per prompt, in file order) and {split}_processed.data.
Output <out_dir>/cache/raw__{split}__{site}/layer_{k:02d}.npy (+ .json sidecar), index.npz, index.json
       site n1   = last digit token of a   (special_positions[1])
       site n2   = last digit token of b   (special_positions[3])
       site last = last prompt token       (special_positions[4])
Upstream layer index l in prober/analysis/draw equals k - 1 here (upstream skips the embedding layer).

Usage: python restage_cache.py <emb_dir> <out_dir> <model_id> <revision> <num_layers> <dtype> <upstream_commit> [compact]
  compact: the .embeds arrays were written by compact_shim.py (X[a_last:]), so row = position - a_last.
"""
import hashlib
import json
import os
import sys

import numpy as np

emb, out, model_id, rev, L, dtype, commit = sys.argv[1:8]
L = int(L)
COMPACT = len(sys.argv) > 8 and sys.argv[8] == "compact"
SITES = {"n1": 1, "n2": 3, "last": 4}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


for split in ["train", "val", "test"]:
    recs = [json.loads(l) for l in open(os.path.join(emb, f"{split}_processed.data"), encoding="utf-8")]
    pos = {s: np.array([r["special_positions"][i] for r in recs]) for s, i in SITES.items()}
    off = np.array([r["special_positions"][1] for r in recs]) if COMPACT else np.zeros(len(recs), dtype=int)
    for site in SITES:
        d = os.path.join(out, "cache", f"raw__{split}__{site}")
        os.makedirs(d, exist_ok=True)
        np.savez(os.path.join(d, "index.npz"), id=np.array([r["id"] for r in recs]), a=np.array([r["a"] for r in recs]),
                 b=np.array([r["b"] for r in recs]), golden=np.array([r["golden"] for r in recs]),
                 predicted=np.array([r["predicted"] for r in recs]), digit=np.array([r["digit"] for r in recs]),
                 position=pos[site])
        json.dump({"rows": len(recs), "columns": ["id", "a", "b", "golden", "predicted", "digit", "position"],
                   "note": "predicted = parsed greedy answer from upstream refactor_embeds.py (0 = unparseable)"},
                  open(os.path.join(d, "index.json"), "w"), indent=1)
    for k in range(L + 1):
        arrs = {s: [] for s in SITES}
        with open(os.path.join(emb, f"{split}_layer_{k}.embeds"), "rb") as fh:
            for j in range(len(recs)):
                X = np.load(fh)
                assert X.shape[0] == pos["last"][j] + 1 - off[j], (split, k, j, X.shape)
                for s in SITES:
                    arrs[s].append(X[pos[s][j] - off[j]])
        for s in SITES:
            d = os.path.join(out, "cache", f"raw__{split}__{s}")
            p = os.path.join(d, f"layer_{k:02d}.npy")
            np.save(p, np.stack(arrs[s]))
            json.dump({"model_id": model_id, "revision": rev, "dataset": "NumProbe data/raw.jsonl", "split": split,
                       "examples": len(recs), "layer": k, "layer_convention": "hidden_states[k], 0 = embeddings; "
                       "upstream probe layer = k-1; k = L is after the final norm in HF Llama/Mistral",
                       "token_position": s, "stream": "residual (HF output_hidden_states, prompt forward pass)",
                       "dtype": dtype, "attn_implementation": "transformers default",
                       "prompt": "Question: What is the sum of {a} and {b} ?\\nAnswer: ",
                       "protocol": "prompt only; o labels from greedy generation, max_new_tokens 30",
                       "source": "public", "upstream": "https://github.com/solitaryzero/NumProbe", "commit": commit,
                       "seed": None, "sha256": sha256(p)}, open(p[:-4] + ".json", "w"), indent=1)
    print(split, "done")
