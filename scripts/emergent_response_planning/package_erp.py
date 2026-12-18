"""Package one model's ERP run into the bucket layout (spec.md §2.7), upload, verify, free disk.

  <study>/<phase>/<model-key>/public/
    cache/<dataset>__last_prompt_token/layer_XX.npy + layer_XX.json, index.npz + index.json
    probes/<train>__seed<S>/<cell>.pth + .json   (validation-selected cell per task and seed)
    run/  responses + labeled responses (pkl), probe result JSONs, logs, config.yaml, pip freezes

"public": activations come from the authors' get_hidden_representations.py at f3c8dbf, run
through erp_compat.py (shims listed in the report).  Features are stored as float16 when
every value fits (|x| < 60000), otherwise float32 for that layer (recorded per layer).

Usage (ext venv: torch + numpy + huggingface_hub with buckets):
  python package_erp.py <model-key> [--upload] [--cleanup]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_erp import DATASETS, MODELS, PREFIX, ROOT, SEEDS, TASKS, UP  # noqa: E402

BUCKET = "hf://buckets/JinesisAutoInterp/generalizable-interpretability/emergent-response-planning"
UPSTREAM = ("https://github.com/niconi19/Emergent-Response-Planning-in-LLMs", "f3c8dbf85a9324a8c180b2e4e4b243d6dcc740ed")
NO_CACHE = [False]
BASELINE = {"llama-3-8B-Instruct", "llama-3-8B", "Qwen2-7B-Instruct", "Qwen2-7B"}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def package(key: str) -> Path:
    hf_id, rev, env, hidden, layers, bs = MODELS[key]
    phase = "baseline" if key in BASELINE else "extensions"
    out = ROOT / "package" / phase / key / "public"
    common = dict(model_key=key, model_id=hf_id, revision=rev, source="public",
                  upstream_repo=UPSTREAM[0], upstream_commit=UPSTREAM[1],
                  shim="scripts/emergent_response_planning/erp_compat.py", env=f"venv-{env}",
                  dtype_model="bfloat16", attn_implementation="eager" if "gemma" in key else "default (sdpa)",
                  extract_batch_size=bs)
    for ds, tmpl in ([] if NO_CACHE[0] else DATASETS):
        name = ds.split("/")[-1]
        feat = UP / f"data/features/{name}/{PREFIX}{tmpl}_{key}_layer_wise.pt"
        lab = UP / f"data/labeled_responses/{name}/{PREFIX}{tmpl}_{key}_labeled_responses.pkl"
        if not feat.exists():
            print(f"missing {feat}", flush=True)
            continue
        cdir = out / "cache" / f"{name}__last_prompt_token"
        if (cdir / "index.json").exists():
            continue
        cdir.mkdir(parents=True, exist_ok=True)
        x = torch.load(feat, map_location="cpu")  # (N, L, H) bf16
        df = pd.read_pickle(lab)
        prompt_idx, aug_idx, label = [], [], []
        for i, row in df.iterrows():
            for j, y in enumerate(row["augmented_labels"]):
                prompt_idx.append(i); aug_idx.append(j); label.append(y)
        assert len(label) == x.shape[0], (name, len(label), x.shape)
        np.savez(cdir / "index.npz", prompt_idx=np.array(prompt_idx), aug_idx=np.array(aug_idx), label=np.array(label, dtype=float))
        meta = dict(common, dataset=ds, prompt_template=tmpl, n_examples=int(x.shape[0]), n_prompts=int(len(df)),
                    feature_site="last token of (chat-formatted prompt [+ truncated response for augmented rows]); "
                                 "hidden_states[0..num_hidden_layers-1] as in upstream (embeddings .. layer L-1; final layer output not stored)",
                    pooling="last_token", protocol="on-policy greedy responses (vLLM), upstream 'balanced' augmentation seed 77",
                    created=time.strftime("%Y-%m-%d %H:%M:%S"))
        json.dump(dict(meta, columns=["prompt_idx", "aug_idx", "label"], sha256=sha256(cdir / "index.npz")), open(cdir / "index.json", "w"), indent=1)
        for layer in range(x.shape[1]):
            a = x[:, layer].float().numpy()
            dt = np.float16 if np.abs(a).max() < 60000 else np.float32
            p = cdir / f"layer_{layer:02d}.npy"
            np.save(p, a.astype(dt))
            json.dump(dict(meta, layer=layer, hidden_states_index=layer, shape=list(a.shape), dtype=str(np.dtype(dt)),
                           sha256=sha256(p)), open(cdir / f"layer_{layer:02d}.json", "w"), indent=1)
        print(f"cache {name}: {tuple(x.shape)}", flush=True)
    # validation-selected probes
    for tr, te, tmpl in TASKS:
        name = tr.split("/")[-1]
        for s in SEEDS:
            res = UP / f"data/results/{name}/{s}/{PREFIX}{tmpl}_{key}_results.json"
            if not res.exists():
                continue
            scores = json.load(open(res))[0]["scores"]
            reg = tmpl in ("token_length", "cot_reasoning")
            cells = [(v, hs, l) for hs, d in scores.items() for l, v in d["val"].items()]
            v, hs, l = (min if reg else max)(cells)
            src = UP / f"data/probe_states/{name}/{s}/{PREFIX}{tmpl}_{key}_layer_{l}_hiddenSize_{hs}.pt"
            pdir = out / "probes" / f"{name}__seed{s}"
            pdir.mkdir(parents=True, exist_ok=True)
            dst = pdir / f"layer_{l}__hidden_{hs}.pth"
            if dst.exists() and not src.exists():  # packaged earlier; unselected states trimmed since
                continue
            shutil.copy(src, dst)
            json.dump(dict(common, train_dataset=tr, cross_test_dataset=te, prompt_template=tmpl, seed=s, layer=l, hidden_size=int(hs),
                           selection="best upstream validation score over 11 hidden sizes x all layers (+ all_layers concat)",
                           val_score=v, val_metric="MSE on standardized labels" if reg else "accuracy",
                           test_score=scores[hs]["test"][l],
                           module="nn.Sequential(Linear(d_in, h), ReLU(), Linear(h, out)" + ("" if reg else ", Softmax(dim=1)") + ")",
                           input_cache=f"cache/{name}__last_prompt_token/layer_{int(l):02d}.npy" if l != "all_layers" else f"cache/{name}__last_prompt_token/ (all layers concatenated)",
                           sha256=sha256(dst)), open(pdir / f"layer_{l}__hidden_{hs}.json", "w"), indent=1)
    # run artifacts
    run = out / "run"
    run.mkdir(parents=True, exist_ok=True)
    for sub in ("responses", "labeled_responses", "results"):
        for p in (UP / "data" / sub).rglob(f"*_{key}_*"):
            if p.suffix in (".pkl", ".json"):
                d = run / sub / p.relative_to(UP / "data" / sub)
                d.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(p, d)
    if (ROOT / "logs" / key).exists():
        shutil.copytree(ROOT / "logs" / key, run / "logs", dirs_exist_ok=True)
    shutil.copy(UP / "config.yaml", run / "config.yaml")
    for f in ROOT.glob("pip_freeze_*.txt"):
        shutil.copy(f, run / f.name)
    return out


def local_sizes(d: Path) -> dict:
    return {str(p.relative_to(d)): p.stat().st_size for p in d.rglob("*") if p.is_file()}


def upload(key: str, out: Path) -> bool:
    phase = out.parent.parent.name
    dest = f"{BUCKET}/{phase}/{key}/public"
    hf = str(ROOT / "venv-ext/bin/hf")
    subprocess.run([hf, "buckets", "sync", str(out), dest], check=True)
    ls = subprocess.run([hf, "buckets", "ls", dest, "-R", "--format", "json"], capture_output=True, text=True)
    try:
        remote = {e["path"].split(f"{key}/public/", 1)[-1]: e.get("size") for e in json.loads(ls.stdout) if e.get("type", "file") == "file"}
    except Exception:
        print("could not parse listing; raw:\n" + ls.stdout[:2000] + ls.stderr[:2000])
        return False
    loc = local_sizes(out)
    bad = [k for k, v in loc.items() if remote.get(k) != v]
    print(f"upload {key}: {len(loc)} local files, {len(remote)} remote, mismatched {len(bad)} {bad[:5]}", flush=True)
    return not bad


def trim(key: str, out: Path) -> None:
    """Free disk while an upload is pending: drop probe states not selected into out/probes
    (the selected ones are packaged; results JSONs keep every cell's scores)."""
    n = 0
    for p in (UP / "data/probe_states").rglob(f"*_{key}_layer_*.pt"):
        p.unlink(); n += 1
    print(f"trimmed {n} unselected probe states of {key} (selected copies in {out / 'probes'})", flush=True)


def drop_features(key: str) -> None:
    """Last resort when disk runs out with the upload still blocked: delete the activations.
    They are rebuildable: the labeled responses (data/labeled/...pkl) stay, and
    `run_erp.py prepare <key>` re-extracts only the missing features."""
    n = 0
    for p in (UP / "data/features").rglob(f"*_{key}_layer_wise*"):
        p.unlink(); n += 1
    print(f"dropped {n} feature files of {key} (rebuild with run_erp.py prepare {key})", flush=True)


def cleanup(key: str, out: Path) -> None:
    for p in list((UP / "data/features").rglob(f"*_{key}_layer_wise.pt")) + list((UP / "data/probe_states").rglob(f"*_{key}_layer_*.pt")):
        p.unlink()
    shutil.rmtree(out / "cache", ignore_errors=True)
    shutil.rmtree(out / "probes", ignore_errors=True)
    print(f"cleaned {key}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("key"); ap.add_argument("--upload", action="store_true"); ap.add_argument("--cleanup", action="store_true")
    ap.add_argument("--trim", action="store_true", help="package, then delete probe states (keeps packaged selections)")
    ap.add_argument("--no-cache", action="store_true", help="skip writing cache/ (features stay in data/features)")
    ap.add_argument("--drop-features", action="store_true", help="with --trim: also delete data/features (rebuildable)")
    a = ap.parse_args()
    if a.no_cache:
        NO_CACHE[0] = True
    out = package(a.key)
    if a.trim:
        trim(a.key, out)
        if a.drop_features:
            drop_features(a.key)
    ok = upload(a.key, out) if a.upload else False
    if a.cleanup and ok:
        cleanup(a.key, out)
    elif a.cleanup:
        print("NOT cleaning: upload not verified", flush=True)
    if a.upload and not ok:
        sys.exit(1)
