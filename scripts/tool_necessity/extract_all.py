"""Wrapper around the authors' extract_hidden_states.py: load the model once, then call the
upstream extract_hidden_states_batched() unchanged for every cluster x position, saving files
with the exact upstream names/layout (clusters/<model>/<data_name>/<cluster>/<cluster>_L<l>_K<k>.pt).

Equivalent to running extract_hidden_states.py --layers 1..L --position k for each of the 4 formatted
files and each k in -1..-20 (the paper's sweep), without reloading the model 80 times per domain.
Model loading mirrors upstream main(): fp16, device_map="auto", pad_token=eos if missing.

Run from inside a copy of the upstream repo, after format_input.py has written
data/<data_name>/formatted-<cluster>-<model_basename>.json for all four clusters.

Usage: python extract_all.py --model Qwen/Qwen3-8B --data_name truthfulqa [--positions 20] [--batch_size 8]
       [--revision <sha>]
"""

import argparse
import json
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.getcwd())
from extract_hidden_states import extract_hidden_states_batched, load_dataset  # noqa: E402
from position_spec import PositionSpec  # noqa: E402

CLUSTERS = ["necessary_called", "necessary_Notcalled", "unnecessary_called", "unnecessary_Notcalled"]

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--data_name", required=True)
ap.add_argument("--positions", type=int, default=20)
ap.add_argument("--batch_size", type=int, default=8)
ap.add_argument("--revision", default=None)
ap.add_argument("--output_dir", default="clusters")
ap.add_argument("--one_pass", action="store_true", help="one forward pass per batch for all K (verified path)")
args = ap.parse_args()

basename = args.model.split("/")[-1]
tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, output_hidden_states=True,
                                             torch_dtype=torch.float16, device_map="auto", low_cpu_mem_usage=True).eval()
device = next(model.parameters()).device
layers = list(range(1, model.config.num_hidden_layers + 1))
meta = dict(model=args.model, revision=args.revision, data_name=args.data_name, layers=layers,
            positions=list(range(-1, -args.positions - 1, -1)), dtype="float16", batch_size=args.batch_size, one_pass=args.one_pass,
            padding_side=tok.padding_side, torch=torch.__version__,
            transformers=__import__("transformers").__version__, files={})
def extract_one_pass(queries, positions):
    """Same tokenisation, forward pass and index rule (seq_len + K) as the upstream function, but one
    forward pass per batch for all K. Only used after checking it is bit-identical to the upstream path."""
    res = {(k, l): [] for k in positions for l in layers}
    for i in range(0, len(queries), args.batch_size):
        inp = tok(queries[i:i + args.batch_size], return_tensors="pt", padding=True, truncation=True, max_length=2048)
        ids, am = inp["input_ids"].to(device), inp["attention_mask"].to(device)
        with torch.no_grad():
            hs = model(input_ids=ids, attention_mask=am, output_hidden_states=True).hidden_states
        seq = am.sum(1)
        for k in positions:
            idx = seq + k
            assert (idx >= 0).all()
            rows = torch.arange(ids.shape[0], device=device)
            for l in layers:
                res[(k, l)].append(hs[l][rows, idx, :].cpu())
    return {key: torch.cat(v) for key, v in res.items()}


for c in CLUSTERS:
    queries = load_dataset(f"data/{args.data_name}/formatted-{c}-{basename}.json")
    out = os.path.join(args.output_dir, basename, args.data_name, c)
    os.makedirs(out, exist_ok=True)
    if args.one_pass:
        t0 = time.time()
        pos = list(range(-1, -args.positions - 1, -1))
        hs = extract_one_pass(queries, pos)
        for (k, l), t in hs.items():
            torch.save(t, os.path.join(out, f"{c}_L{l}_K{k}.pt"))
        meta["files"][f"{c}/one_pass"] = dict(n=len(queries), seconds=round(time.time() - t0, 1))
        print(f"{c} one-pass: {len(queries)} x {len(layers)} layers x {len(pos)} K in {time.time() - t0:.0f}s", flush=True)
        continue
    for k in range(-1, -args.positions - 1, -1):
        spec = PositionSpec.from_cli_args(str(k))
        if all(os.path.exists(os.path.join(out, f"{c}_L{l}_{spec.to_filename_safe()}.pt")) for l in layers):
            continue  # resumable
        t0 = time.time()
        hs = extract_hidden_states_batched(queries, model, tok, layers, spec, args.batch_size, device)
        for l, t in hs.items():
            torch.save(t, os.path.join(out, f"{c}_L{l}_{spec.to_filename_safe()}.pt"))
        meta["files"][f"{c}/K{k}"] = dict(n=len(queries), seconds=round(time.time() - t0, 1))
        print(f"{c} K{k}: {len(queries)} x {len(layers)} layers in {time.time() - t0:.0f}s", flush=True)
json.dump(meta, open(os.path.join(args.output_dir, basename, args.data_name, "extract_meta.json"), "w"), indent=1)
