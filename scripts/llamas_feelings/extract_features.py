"""Extract per-layer pooled hidden states with the upstream LLM-SentimentProber code.

Upstream `main.py` re-runs the full forward pass once per (layer, pooling) pair
(6 x num_layers passes per dataset). This wrapper runs the forward pass once per
batch and then calls the *unchanged* upstream
`SentimentProbingToolkit.get_hidden_states` for every (layer, pooling) pair on
that batch, with the model replaced by a memo that returns the cached outputs.
Tokenisation, dtype selection, autocast, layer indexing (`hidden_states[i]`,
i in range(num_hidden_layers)) and the pooling arithmetic are therefore the
upstream code paths. Output-only side effects (tqdm bars, per-call
`gc.collect()` / `torch.cuda.empty_cache()`, INFO logs) are silenced.

Output: one .npy memmap per (dataset, split, pooling), model-dtype exact,
array of shape (N, num_layers, D), a labels .npy per split, and a JSON sidecar.
`concat-mean-max-min` is not stored: upstream computes it as
torch.cat((mean, max, min), dim=1) in the model dtype, which equals the
concatenation of the stored mean/max/min features exactly.

Run from anywhere; --upstream points at the upstream `src/` directory (the
script chdirs there because upstream uses relative paths for datasets/ and
models/).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch

POOLINGS = ["mean", "last-token", "max", "min", "attention"]


class _NoBar:
    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def update(self, *a, **k):
        pass


class MemoModel:
    """Stands in for toolkit.model: one real forward per distinct batch."""

    def __init__(self, real):
        self.real = real
        self._ids = None
        self._out = None
        self.forwards = 0

    @property
    def dtype(self):
        return self.real.dtype

    def get_input_embeddings(self):
        return self.real.get_input_embeddings()

    def __call__(self, **inputs):
        ids = inputs["input_ids"]
        if self._ids is None or self._ids.shape != ids.shape or not torch.equal(self._ids, ids):
            self._out = None
            self._out = self.real(**inputs)
            self._ids = ids.clone()
            self.forwards += 1
        return self._out

    def reset(self):
        self._ids = None
        self._out = None


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def text_config_alias(model) -> str | None:
    """Multimodal checkpoints (e.g. Gemma-3 4B/12B load as Gemma3ForConditionalGeneration) keep the
    decoder's num_hidden_layers / hidden_size under config.text_config. Upstream reads them from the
    top-level config, so alias them there. Nothing else changes: the forward pass, hidden_states and
    pooling are upstream's. Returns a note for the sidecars, or None when no alias was needed."""
    cfg = model.config
    if getattr(cfg, "num_hidden_layers", None) is None and getattr(cfg, "text_config", None) is not None:
        cfg.num_hidden_layers = cfg.text_config.num_hidden_layers
        cfg.hidden_size = cfg.text_config.hidden_size
        return (f"config.num_hidden_layers/hidden_size aliased from text_config "
                f"({cfg.num_hidden_layers}, {cfg.hidden_size}) so upstream get_total_layers works; {type(model).__name__}")
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--datasets", nargs="+", default=["sst2", "rotten_tomatoes", "reduced_imdb", "reduced_emotion"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--execution-mode", default="multi_gpu_single_node")
    ap.add_argument("--limit", type=int, default=0, help="first N train and test rows only (smoke)")
    ap.add_argument("--upstream-commit", default="705f7148d16b314bdd06595250cff3c9ba9bfcff")
    ap.add_argument("--revision", default="", help="HF model revision recorded in sidecars")
    ap.add_argument("--git-commit", default="", help="this repo's commit for the wrapper")
    ap.add_argument("--layers", default="", help="--fast only: comma list of layers stored for mean/max/min/attention (default all)")
    ap.add_argument("--last-layers", default="", help="--fast only: comma list of layers stored for last-token (default all)")
    ap.add_argument("--fast", action="store_true", help="one upstream call per batch + upstream pooling expressions for the rest")
    args = ap.parse_args()

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(args.upstream)
    sys.path.insert(0, str(Path(args.upstream).resolve()))

    import probe  # upstream
    import utils  # upstream

    utils.set_seed(42)
    logging.getLogger().setLevel(logging.WARNING)
    # output-only side effects of the upstream extraction loop
    probe.tqdm = _NoBar
    probe.gc = types.SimpleNamespace(collect=lambda: 0)
    real_empty_cache = torch.cuda.empty_cache
    torch.cuda.empty_cache = lambda: None

    t0 = time.time()
    tk = probe.SentimentProbingToolkit(
        args.model, on_gpu=True, quantize=False, quantization_mode="None",
        checkpoint_path=None, execution_mode=args.execution_mode,
    )
    compat = text_config_alias(tk.model)
    num_layers = tk.get_total_layers()
    real = tk.model
    memo = MemoModel(real)
    tk.model = memo
    # tokenisation is identical for every (layer, pooling) call on a batch: memoise it too
    real_tok = tk.tokenizer
    tok_cache = {}

    class MemoTok:
        def __getattr__(self, name):
            return getattr(real_tok, name)

        def __call__(self, texts, **kw):
            key = (tuple(texts), tuple(sorted(kw.items())))
            if key not in tok_cache:
                tok_cache.clear()
                tok_cache[key] = real_tok(texts, **kw)
            return tok_cache[key]

    tk.tokenizer = MemoTok()
    dtype = str(real.dtype)
    if real.dtype == torch.float16:
        store_np, store_view, store_desc = np.float16, torch.float16, "float16 (exact: model dtype)"
    elif real.dtype == torch.bfloat16:
        store_np, store_view, store_desc = np.uint16, torch.int16, "bfloat16 bit pattern stored as uint16"
    else:
        store_np, store_view, store_desc = np.float32, torch.float32, "float32"
    attn_impl = getattr(real.config, "_attn_implementation", None)
    print(f"loaded {args.model} layers={num_layers} dtype={dtype} attn={attn_impl} "
          f"padding_side={tk.tokenizer.padding_side} pad={tk.tokenizer.pad_token!r} "
          f"in {time.time()-t0:.0f}s", flush=True)

    for ds in args.datasets:
        tr_x, tr_y, te_x, te_y = utils.load_sentiment_data(ds)
        if args.limit:
            tr_x, tr_y, te_x, te_y = tr_x[: args.limit], tr_y[: args.limit], te_x[: args.limit], te_y[: args.limit]
        for split, texts, labels in (("train", tr_x, tr_y), ("test", te_x, te_y)):
            t1 = time.time()
            if (out / f"{ds}__{split}__{POOLINGS[-1]}.json").exists():
                print(f"{ds}/{split}: exists, skipping", flush=True)
                continue
            dim = real.config.hidden_size
            if args.fast:  # layer-major, optional layer subset
                sel = {p: ([int(x) for x in (args.last_layers if p == "last-token" else args.layers).split(",")]
                           if (args.last_layers if p == "last-token" else args.layers) else list(range(num_layers)))
                       for p in POOLINGS}
                mm = {p: np.lib.format.open_memmap(out / f"{ds}__{split}__{p}.npy.part", mode="w+", dtype=store_np,
                                                   shape=(len(sel[p]), len(texts), dim)) for p in POOLINGS}
            else:
                sel = None
                mm = {p: np.lib.format.open_memmap(out / f"{ds}__{split}__{p}.npy.part", mode="w+", dtype=store_np,
                                                   shape=(len(texts), num_layers, dim)) for p in POOLINGS}
            bs = args.batch_size
            for start in range(0, len(texts), bs):
                batch = texts[start: start + bs]
                memo.reset()
                if args.fast:
                    # Forward pass through the upstream path (tokenisation, autocast), then
                    # upstream's per-layer pooling expressions (probe.py get_hidden_states),
                    # applied to the same per-layer tensors without per-call overhead.
                    ci = (start // bs)
                    chk_layer, chk_pool = ci % num_layers, POOLINGS[ci % len(POOLINGS)]
                    ref = tk.get_hidden_states(batch, layer_idx=chk_layer, batch_size=len(batch), pooling_method=chk_pool)
                    hs_all = memo._out.hidden_states
                    outs = {p: [] for p in POOLINGS}
                    for layer in range(num_layers):
                        h = hs_all[layer]
                        outs["mean"].append(h.mean(dim=1))
                        outs["last-token"].append(h[:, -1, :])
                        outs["max"].append(h.max(dim=1)[0])
                        outs["min"].append(h.min(dim=1)[0])
                        w = torch.softmax(h.mean(dim=-1), dim=1).unsqueeze(-1)
                        outs["attention"].append((h * w).sum(dim=1))
                    for p in POOLINGS:
                        t = torch.stack([outs[p][i] for i in sel[p]], dim=0).cpu()  # (L_sel, B, D)
                        mm[p][:, start: start + len(batch)] = t.view(store_view).numpy()
                    # every batch: one (layer, pooling) pair must equal the unchanged upstream call exactly
                    assert torch.equal(torch.stack(outs[chk_pool], dim=1)[:, chk_layer, :].float().cpu(),
                                       torch.from_numpy(ref)), (start, chk_layer, chk_pool)
                    del hs_all, outs
                else:
                    for layer in range(num_layers):
                        for p in POOLINGS:
                            arr = tk.get_hidden_states(batch, layer_idx=layer, batch_size=len(batch), pooling_method=p)
                            t = torch.from_numpy(arr).to(real.dtype)
                            # must be exact: upstream returns float32 casts of model-dtype tensors
                            assert torch.equal(t.float(), torch.from_numpy(arr))
                            mm[p][start: start + len(batch), layer, :] = t.view(store_view).numpy()
                memo.reset()
                real_empty_cache()
            np.save(out / f"{ds}__{split}__labels.npy", np.asarray(labels, dtype=np.int64))
            for p in POOLINGS:
                mm[p].flush()
                shape = list(mm[p].shape)
                del mm[p]
                os.replace(out / f"{ds}__{split}__{p}.npy.part", out / f"{ds}__{split}__{p}.npy")
                fname = out / f"{ds}__{split}__{p}.npy"
                side = {
                    "model_id": args.model,
                    "revision": args.revision,
                    "dataset": ds,
                    "dataset_file": f"datasets/{ds}_{split}.csv (upstream repo)",
                    "split": split,
                    "n_examples": int(shape[1] if sel else shape[0]),
                    "feature_site": {
                        "stream": "residual (output_hidden_states)",
                        "layers": f"hidden_states[0..{num_layers-1}] (0 = embedding output; upstream range(num_hidden_layers), final block output not included)",
                        "pooling": p,
                        "token_positions": (f"tokenizer(padding='max_length', max_length=128, truncation=True), tokenizer default "
                                            f"padding_side={real_tok.padding_side!r}, pad={real_tok.pad_token!r}; pooling over all 128 positions "
                                            f"incl. padding; last-token = position 127"),
                    },
                    "array": {"format": "npy", "shape": shape, "dtype": store_desc,
                              "axes": "(layer, example, hidden)" if sel else "(example, layer, hidden)",
                              "labels_file": f"{ds}__{split}__labels.npy",
                              **({"layers": sel[p]} if sel else {})},
                    "model_dtype": dtype,
                    "model_class": type(real).__name__,
                    "compat_shim": compat,
                    "attn_implementation": attn_impl,
                    "protocol": "raw review text, no chat template, no generation",
                    "source": "public",
                    "upstream_repo": "https://github.com/sisinflab/LLM-SentimentProber",
                    "upstream_commit": args.upstream_commit,
                    "wrapper": ("scripts/llamas_feelings/extract_features.py --fast (forward via upstream get_hidden_states; upstream pooling expressions applied per layer; one (layer, pooling) per batch asserted equal to the unchanged upstream call)"
                                if args.fast else "scripts/llamas_feelings/extract_features.py (memoised forward; upstream get_hidden_states pooling called unchanged)"),
                    "wrapper_git_commit": args.git_commit,
                    "seed": 42,
                    "torch": torch.__version__,
                    "run_time_s": round(time.time() - t1, 1),
                    "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "sha256": sha256(fname),
                }
                with open(fname.with_suffix(".json"), "w") as f:
                    json.dump(side, f, indent=2)
            print(f"{ds}/{split}: n={len(texts)} forwards={memo.forwards} {time.time()-t1:.0f}s", flush=True)
            memo.forwards = 0
    print(f"done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
