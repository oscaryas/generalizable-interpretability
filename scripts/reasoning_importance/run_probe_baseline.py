"""Baseline wrapper around the authors' train_removability_classifier.py (upstream commit
ceeb7201b55858476a21e9e63e145ba2916ab159), run on the labels in their released results.tar.gz.

Every computational step calls the authors' own functions, imported from an unmodified,
hashed copy of the upstream code (<run_dir>):
  labels      load_step_removability_labels, get_removable_nonremovable_lists
  activations _cache_prompt_activations, compute_activation_embeddings, compute_nocontext_embeddings
  split       set_deterministic, balance_and_split
  probe       create_classifier, train_classifier
The only execution change: upstream caches the full (L+1, S, D) hidden states of every
prompt in RAM before slicing (about 37 GB for DS-1.5B MATH-500, far more for larger
models). This wrapper calls the same functions one prompt at a time (context) or in chunks
of 256 sentences (no context) and keeps only the token-averaged (L, D) step embedding.
The Linear/MLP (D,) inputs are derived from the stored (L, D) tensor by .mean(0), the same
op order as upstream (_extract_from_hidden_states: mean over tokens, then over layers).

Subcommands
  extract  --run-dir R --model-name M --dataset D --model-path P --out DIR [--device cpu|mps]
  train    --run-dir R --model-name M --dataset D --emb DIR --out CSV [--configs ...]
"""

import argparse
import hashlib
import json
import os
import sys
import time

CONFIGS = {
    # paper row label -> (mode, classifier_type, probe_hidden_dim, probe_mlp_layers)
    "Context, All Layers, Linear": ("ctx", "linear", 4096, 2),
    "Context, All Layers, MLP (h=128, L=2)": ("ctx", "mlp", 128, 2),
    "Context, All Layers, MLP (h=128, L=5)": ("ctx", "mlp", 128, 5),
    "Context, All Layers, MLP (h=256, L=2)": ("ctx", "mlp", 256, 2),
    "Context, All Layers, MLP (h=256, L=5)": ("ctx", "mlp", 256, 5),
    "Context, All Layers, LW-Linear": ("ctx", "layerwise_linear", 4096, 2),
    "Context, All Layers, LW-MLP (h=16)": ("ctx", "layerwise_mlp", 16, 2),
    "Context, All Layers, LW-MLP (h=128)": ("ctx", "layerwise_mlp", 128, 2),
    "Context, All Layers, LW-MLP (h=1024)": ("ctx", "layerwise_mlp", 1024, 2),
    "Context, All Layers, LW-MLP (h=4096)": ("ctx", "layerwise_mlp", 4096, 2),
}
CONFIGS.update({k.replace("Context", "No Context", 1): ("noctx",) + v[1:] for k, v in list(CONFIGS.items())})
SEEDS = [42, 43, 44]


def import_upstream(run_dir):
    os.chdir(run_dir)
    sys.path.insert(0, run_dir)
    import train_removability_classifier as trc  # noqa: F401
    import general_utils as gu  # noqa: F401
    return trc, gu


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_items(trc, model_name, dataset):
    labels, steps = trc.load_step_removability_labels(model_name, 0.8, 0.8, dataset=dataset)
    rem, non = trc.get_removable_nonremovable_lists(labels, steps, context=True)
    return rem, non


def cmd_extract(a):
    import torch
    trc, gu = import_upstream(a.run_dir)
    rem, non = load_items(trc, a.model_name, a.dataset)
    items = rem + non
    # Same dtype rule as upstream run_analysis: bf16, except gpt-oss which keeps its checkpoint dtype.
    dtype = torch.bfloat16 if "gpt" not in a.model_path.lower() else None
    model, tok = gu.load_model(a.model_path, dtype=dtype, device_map=a.device)
    if a.padding_side:
        # Diagnostic only: transformers 4.x loads the DS-R1-Distill tokenizers as LlamaTokenizerFast,
        # which pads LEFT; transformers 5 pads right. Upstream slices [:seq_len] (assumes right padding).
        tok.padding_side = a.padding_side
    L, D = gu.n_layers(model), gu.d_model(model)
    by_prompt = {}
    for it in items:
        by_prompt.setdefault(it["full_prompt"], []).append(it)
    prompts = sorted(by_prompt, key=len)
    if a.limit:
        prompts = prompts[: a.limit]
    ctx = {}
    t0 = time.time()
    for i, p in enumerate([] if a.skip_ctx else prompts):
        group = by_prompt[p]
        cache = trc._cache_prompt_activations(group, model, tok)
        embs = trc.compute_activation_embeddings(group, cache, average_tokens=True, average_layers=False,
                                                 specific_layer=None, desc="ctx")
        assert len(embs) == len(group)
        for it, e in zip(group, embs):
            ctx[(it["entry_key"], it["sentence_idx"])] = e.clone()
        del cache
        if i % 10 == 0:
            print(f"[ctx] {i + 1}/{len(prompts)} prompts, {time.time() - t0:.0f}s", flush=True)
    t_ctx = time.time() - t0
    keys = [(it["entry_key"], it["sentence_idx"]) for it in items
            if a.skip_ctx or (it["entry_key"], it["sentence_idx"]) in ctx]
    sent_of = {(it["entry_key"], it["sentence_idx"]): it["sentence"] for it in items}
    # No-context: each step encoded alone (upstream compute_nocontext_embeddings, max_length 512).
    t0 = time.time()
    uniq = sorted({sent_of[k] for k in keys})
    noctx = {}
    for j in range(0, len(uniq), 256):
        chunk = uniq[j: j + 256]
        embs = trc.compute_nocontext_embeddings(chunk, model, tok, "layerwise_mlp", None, batch_size=32)
        assert len(embs) == len(chunk)
        noctx.update({s: e.clone() for s, e in zip(chunk, embs)})
        print(f"[noctx] {j + len(chunk)}/{len(uniq)} sentences, {time.time() - t0:.0f}s", flush=True)
    t_noctx = time.time() - t0
    os.makedirs(a.out, exist_ok=True)
    ctx_t = torch.stack([ctx[k] for k in keys]) if ctx else torch.empty(0)
    noctx_t = torch.stack([noctx[sent_of[k]] for k in keys])
    torch.save({"keys": keys, "ctx": ctx_t, "noctx": noctx_t, "num_layers": L, "hidden_dim": D},
               os.path.join(a.out, "embeddings.pt"))
    meta = dict(model_name=a.model_name, model_path=a.model_path, dataset=a.dataset, device=a.device,
                dtype=str(next(model.parameters()).dtype), n_items=len(keys), n_prompts=len(prompts), num_layers=L, hidden_dim=D,
                ctx_shape=list(ctx_t.shape), noctx_shape=list(noctx_t.shape),
                seconds_ctx=round(t_ctx, 1), seconds_noctx=round(t_noctx, 1),
                feature_site="residual stream hidden_states[1..L] (embeddings skipped), token-averaged over step tokens",
                torch=torch.__version__, transformers=__import__("transformers").__version__,
                padding_side=tok.padding_side, sha256=sha256(os.path.join(a.out, "embeddings.pt")))
    json.dump(meta, open(os.path.join(a.out, "embeddings.json"), "w"), indent=2)
    print(json.dumps(meta, indent=2))


def cmd_train(a):
    import numpy as np
    import torch
    trc, gu = import_upstream(a.run_dir)
    rem, non = load_items(trc, a.model_name, a.dataset)
    blob = torch.load(os.path.join(a.emb, "embeddings.pt"), weights_only=False)
    idx = {k: i for i, k in enumerate(blob["keys"])}
    L, D = blob["num_layers"], blob["hidden_dim"]
    rows = []
    configs = a.configs or [c for c in CONFIGS if blob[CONFIGS[c][0]].numel()]
    for label in configs:
        mode, ctype, hdim, mlayers = CONFIGS[label]
        accs = []
        for seed in SEEDS:
            gu.set_deterministic(seed)
            tr, ev, ytr, yev = trc.balance_and_split(rem, non, 0.2, seed, None)
            avg_layers = ctype in ("linear", "mlp")

            def emb(items):
                out = []
                for it in items:
                    e = blob[mode][idx[(it["entry_key"], it["sentence_idx"])]]
                    out.append(e.mean(dim=0) if avg_layers else e)
                return out

            etr, eev = emb(tr), emb(ev)
            clf = trc.create_classifier(ctype, L, D, hdim, probe_mlp_layers=mlayers)
            _, res, _ = trc.train_classifier(clf, etr, ytr, eev, yev, 30, 32, 3e-4, 1e-4)
            best = res["best_eval_accuracy"]
            accs.append(best)
            ep = res["epoch_results"]
            rows.append(dict(model=a.model_name, dataset=a.dataset, config=label, seed=seed, n_train=len(etr),
                             n_eval=len(eev), best_eval_acc=best,
                             best_epoch=1 + int(np.argmax([r["eval_accuracy"] for r in ep])),
                             last_epoch_eval_acc=ep[-1]["eval_accuracy"]))
            print(f"{label} seed {seed}: best {best:.4f} (n_eval {len(eev)})", flush=True)
        print(f"== {label}: {100 * np.mean(accs):.2f} +- {100 * np.std(accs):.2f}", flush=True)
    import csv
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    t = sub.add_parser("train")
    for s in (e, t):
        s.add_argument("--run-dir", required=True)
        s.add_argument("--model-name", required=True)
        s.add_argument("--dataset", required=True)
        s.add_argument("--out", required=True)
    e.add_argument("--model-path", required=True)
    e.add_argument("--device", default="cpu")
    e.add_argument("--limit", type=int, default=0)
    e.add_argument("--padding-side", choices=["left", "right"], default=None)
    e.add_argument("--skip-ctx", action="store_true")
    t.add_argument("--emb", required=True)
    t.add_argument("--configs", nargs="*")
    a = p.parse_args()
    a.run_dir = os.path.abspath(a.run_dir)
    a.out = os.path.abspath(a.out)
    if a.cmd == "train":
        a.emb = os.path.abspath(a.emb)
    {"extract": cmd_extract, "train": cmd_train}[a.cmd](a)


if __name__ == "__main__":
    main()
