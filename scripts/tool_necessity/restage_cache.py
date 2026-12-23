"""Restage upstream cluster tensors into the bucket layout (spec section 2.7) and write sidecars.

clusters/<base>/<data_name>/<cluster>/<cluster>_L<l>_K<k>.pt  ->
  <out>/cache/<dataset>__K<k>/layer_<ll>.npy (+ .json), index.npz (+ index.json)
Row order is probe.py's necessity order: N-C, N-NC, UN-C, UN-NC (released raw_data order within each).
Optionally converts fitted probe .npz files into nn.Linear .pth state dicts with sidecars.

Usage (inside the upstream repo copy):
  python restage_cache.py --model Qwen/Qwen3-8B --revision <sha> --out /workspace/stage/qwen3-8b/public \
      [--probes_dir refit/pos_weight/rep1] [--commit d521b3b0...]
"""

import argparse
import glob
import hashlib
import json
import os
import re

import numpy as np
import torch

CL = ["necessary_called", "necessary_Notcalled", "unnecessary_called", "unnecessary_Notcalled"]
DS = {"truthfulqa": "truthfulqa", "math_arithmetic_union": "arithmetic"}

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--revision", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--probes_dir", default=None)
ap.add_argument("--probe_set", default="refit")
ap.add_argument("--probe_config", default="{}")
ap.add_argument("--commit", default="d521b3b0f86c12b10248a81c3d47cd79f85515c1")
ap.add_argument("--extractor", default="scripts/tool_necessity/extract_all.py")
args = ap.parse_args()
base = args.model.split("/")[-1]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


meta_common = dict(model_id=args.model, revision=args.revision, source="public",
                   upstream_repo="https://github.com/chengez/Tool-Cognition-Action", upstream_commit=args.commit,
                   extraction="upstream extract_hidden_states_batched semantics via " + args.extractor,
                   dtype="float16", attn_implementation="sdpa (transformers default)", stream="residual (output_hidden_states)",
                   prompt_protocol="released raw_data prompts formatted by upstream format_input.py (model-specific Jinja "
                                   "template + tool spec, generation prompt); no generation; labels from released splits",
                   seed=None)
for dn, dkey in DS.items():
    root = f"clusters/{base}/{dn}"
    if not os.path.isdir(root):
        continue
    xm = json.load(open(os.path.join(root, "extract_meta.json"))) if os.path.exists(os.path.join(root, "extract_meta.json")) else {}
    ids, clus = [], []
    for c in CL:
        recs = json.load(open(f"raw_data/{dn}/{base}/{c}.json"))
        ids += [r["id"] for r in recs]; clus += [c] * len(recs)
    clus = np.array(clus)
    nec = np.array([c.startswith("necessary") for c in clus], dtype=np.int8)
    act = np.array([c.endswith("_called") for c in clus], dtype=np.int8)
    ks = sorted({int(re.search(r"_K(-?\d+)\.pt$", f).group(1)) for f in glob.glob(f"{root}/necessary_called/*.pt")}, reverse=True)
    layers = sorted({int(re.search(r"_L(\d+)_", f).group(1)) for f in glob.glob(f"{root}/necessary_called/*.pt")})
    for k in ks:
        d = os.path.join(args.out, "cache", f"{dkey}__K{k}")
        os.makedirs(d, exist_ok=True)
        np.savez(os.path.join(d, "index.npz"), row_id=np.array(ids), cluster=clus, necessity=nec, action=act)
        json.dump(dict(**meta_common, dataset=dkey, split="all (probe.py 70/30 split is np.random.seed(42) permutation of these rows)",
                       n_examples=len(ids), token_position=k, row_order=CL, extract_meta=xm,
                       sha256=sha(os.path.join(d, "index.npz"))), open(os.path.join(d, "index.json"), "w"), indent=1)
        for l in layers:
            x = torch.cat([torch.load(f"{root}/{c}/{c}_L{l}_K{k}.pt") for c in CL]).numpy()
            assert x.shape[0] == len(ids)
            p = os.path.join(d, f"layer_{l:02d}.npy")
            np.save(p, x)
            json.dump(dict(**meta_common, dataset=dkey, n_examples=len(ids), shape=list(x.shape), layer=l,
                           layer_indexing="hidden_states[layer], 0 = embeddings", token_position=k, sha256=sha(p)),
                      open(p[:-4] + ".json", "w"), indent=1)
        print(dkey, k, "done", flush=True)
    if args.probes_dir:
        for kind in ("necessity", "action"):
            wd = os.path.join(args.probes_dir, f"probe_weights_{kind}", base, dn)
            if not os.path.isdir(wd):
                continue
            pd = os.path.join(args.out, "probes", f"{args.probe_set}-{kind}", dkey)
            os.makedirs(pd, exist_ok=True)
            for f in sorted(os.listdir(wd)):
                m = re.match(rf"probe_weights_{kind}_L(\d+)_K(-?\d+)\.npz", f)
                z = np.load(os.path.join(wd, f))
                lin = torch.nn.Linear(z["weights"].shape[1], 1)
                lin.weight.data = torch.from_numpy(z["weights"]).float(); lin.bias.data = torch.from_numpy(z["bias"]).float()
                p = os.path.join(pd, f"L{int(m.group(1)):02d}_K{m.group(2)}.pth")
                torch.save(lin.state_dict(), p)
                json.dump(dict(model_id=args.model, revision=args.revision, probe=kind, module="nn.Linear(hidden, 1)",
                               input_cache=f"cache/{dkey}__K{m.group(2)}/layer_{int(m.group(1)):02d}.npy",
                               layer=int(m.group(1)), token_position=int(m.group(2)),
                               fitting=json.loads(args.probe_config), split_seed=42, init_seed="unseeded (upstream probe.py)",
                               upstream_commit=args.commit, metrics_log=f"{args.probes_dir}/probe_results_{kind}_log",
                               sha256=sha(p)), open(p[:-4] + ".json", "w"), indent=1)
print("restaged ->", args.out)
