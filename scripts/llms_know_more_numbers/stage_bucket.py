"""Restage one model's upstream outputs into the HF-bucket layout of spec.md §2.7.

Input (upstream format, written by src/get_embeds.py and src/train_probe.py):
  <run>/embeddings/<name>/int_sci_compare/<split>/last_token/layer_<k>.embeds   (k = 1..L, sequential np.save)
  <run>/results/<name>/int_sci_compare/classification_probes.pkl                 (sklearn LogisticRegression per layer)
Output:
  <out>/cache/int_sci_compare__<split>__last_token/layer_XX.npy + layer_XX.json, index.npz + index.json
  <out>/probes/classification_last_token/layer_XX.pth + layer_XX.json  (nn.Linear(hidden, 1) state dict)
Layer XX follows hidden_states[XX] (0 = embeddings), so upstream layer_<k>.embeds -> layer_<k:02d>.npy.

Usage: stage_bucket.py <run_dir> <name> <model_id> <revision> <num_layers> <out_dir> <upstream_commit>
"""
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

run, name, model_id, rev, nl, out, commit = sys.argv[1:8]
run, out, nl = Path(run), Path(out), int(nl)
DS = "int_sci_compare"
URL = "https://github.com/VCY019/Numeracy-Probing"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def read_embeds(p):
    rows = []
    with open(p, "rb") as f:
        while True:
            try:
                rows.append(np.load(f))
            except (EOFError, ValueError):
                break
    return np.stack(rows)


common = dict(model_id=model_id, revision=rev, dataset=DS, stream="residual (hidden_states)", token_position="last token of prompt",
              prompt="'Which is larger, {a} or {b}?' (upstream sample['text']), add_special_tokens=False, no chat template",
              dtype="float16 (upstream torch_dtype=torch.float16)", attn_implementation="transformers default (sdpa)",
              protocol="teacher-forced fixed prompt, no generation", source="public", upstream_repo=URL, upstream_commit=commit,
              seed="data seed 0 (construct_data.py)", created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
labels = {}
for split in ["train", "val", "test"]:
    rows = [json.loads(l) for l in (run / "data" / DS / f"{split}.jsonl").read_text().splitlines()]
    val = lambda s: float(eval(s.replace("×", "*").replace("^", "**")))  # same parser as upstream train_probe.py
    y = np.array([val(r["a"]) > val(r["b"]) for r in rows])
    d = out / "cache" / f"{DS}__{split}__last_token"
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "index.npz", row=np.arange(len(rows)), label=y, digit=np.array([r["digit"] for r in rows]))
    (d / "index.json").write_text(json.dumps(dict(common, split=split, n=len(rows), label="a > b",
                                                  sha256=sha(d / "index.npz")), indent=1))
    for k in range(1, nl + 1):
        X = read_embeds(run / "embeddings" / name / DS / split / "last_token" / f"layer_{k}.embeds")
        assert X.shape[0] == len(rows), (split, k, X.shape)
        f = d / f"layer_{k:02d}.npy"
        np.save(f, X)
        (f.with_suffix(".json")).write_text(json.dumps(dict(common, split=split, n=int(X.shape[0]), layer=k,
                                                            shape=list(X.shape), sha256=sha(f)), indent=1))
    labels[split] = y

pk = run / "results" / name / DS / "classification_probes.pkl"
probes = pickle.load(open(pk, "rb"))["last_token"]
res = {s: json.loads((run / "results" / name / DS / "classification" / "last_token" / f"{s}_results.json").read_text())
       for s in ["val", "test"]}
pd = out / "probes" / "classification_last_token"
pd.mkdir(parents=True, exist_ok=True)
for i, m in enumerate(probes):
    k = i + 1
    lin = torch.nn.Linear(m.coef_.shape[1], 1)
    lin.weight.data = torch.tensor(m.coef_, dtype=torch.float32)
    lin.bias.data = torch.tensor(m.intercept_, dtype=torch.float32)
    f = pd / f"layer_{k:02d}.pth"
    torch.save(lin.state_dict(), f)
    f.with_suffix(".json").write_text(json.dumps(dict(
        common, input_cache=f"cache/{DS}__train__last_token/layer_{k:02d}.npy", layer=k,
        probe="sklearn LogisticRegression(max_iter=10000), C=1, lbfgs, no scaling; positive class = a > b",
        fit="upstream src/train_probe.py --probe_types classification --eval_test", fit_seed=42,
        val_acc=res["val"][i]["val_acc"], test_acc=res["test"][i]["test_acc"], train_acc=res["val"][i]["train_acc"],
        sha256=sha(f)), indent=1))
print("staged", name, sum(1 for _ in out.rglob("*")), "files")
