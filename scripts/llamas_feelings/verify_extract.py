"""Check that cached features equal the unchanged upstream extraction.

Loads the upstream toolkit, recomputes `get_hidden_states` (one full forward
per call, exactly as upstream main.py does) for the first --n texts of a
dataset split at a few (layer, pooling) pairs, and compares with the cache
written by extract_features.py. Also checks the concat pooling against the
concatenation of the cached mean/max/min features.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import torch


def load_cache(feats: Path, ds: str, split: str, pooling: str, n: int, layer: int) -> np.ndarray:
    side = json.loads((feats / f"{ds}__{split}__{pooling}.json").read_text())
    a = np.load(feats / f"{ds}__{split}__{pooling}.npy", mmap_mode="r")
    arr = side["array"]
    if arr.get("axes") == "(layer, example, hidden)":
        li = arr["layers"].index(layer) if "layers" in arr else layer
        return np.asarray(a[li, :n, :])
    return np.asarray(a[:n, layer, :])


def to_f32(a: np.ndarray) -> np.ndarray:
    if a.dtype == np.uint16:
        return (a.astype(np.uint32) << 16).view(np.float32)
    return a.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--feats", required=True)
    ap.add_argument("--dataset", default="sst2")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 5])
    ap.add_argument("--execution-mode", default="multi_gpu_single_node")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    feats = Path(a.feats).resolve()
    os.chdir(a.upstream)
    sys.path.insert(0, str(Path(a.upstream).resolve()))
    import probe
    import utils
    logging.getLogger().setLevel(logging.WARNING)
    utils.set_seed(42)
    tk = probe.SentimentProbingToolkit(a.model, True, False, "None", None, execution_mode=a.execution_mode)
    tr_x, _, te_x, _ = utils.load_sentiment_data(a.dataset)
    texts = (tr_x if a.split == "train" else te_x)[: a.n]
    report = []
    for layer in a.layers:
        for p in ["mean", "last-token", "max", "min", "attention", "concat-mean-max-min"]:
            ref = tk.get_hidden_states(texts, layer_idx=layer, batch_size=32, pooling_method=p)
            if p == "concat-mean-max-min":
                got = np.concatenate([to_f32(load_cache(feats, a.dataset, a.split, q, a.n, layer))
                                      for q in ("mean", "max", "min")], axis=1)
            else:
                got = to_f32(load_cache(feats, a.dataset, a.split, p, a.n, layer))
            diff = float(np.max(np.abs(ref - got)))
            rel = diff / (float(np.max(np.abs(ref))) + 1e-12)
            exact = bool(np.array_equal(ref, got))
            report.append(dict(layer=layer, pooling=p, exact=exact, max_abs_diff=diff, rel=rel))
            print(report[-1], flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
