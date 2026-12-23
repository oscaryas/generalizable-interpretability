"""Run upstream NumProbe scripts unchanged, but store hidden states only from the last digit of a onward.

Upstream get_embeds.py saves every prompt position at every layer (~131 GB for Llama-2-7B in fp32), but
prober.py and analysis.py only ever read positions range(a_last, b_first) + range(b_last, last+1), all
>= a_last = special_positions[1]. This shim, applied at runtime (no upstream file is edited):

  extract  wraps get_embeds.py's np.save so each (seq_len, hidden) array is written as X[a_last:]
           (a_last read from the calling frame's `special_positions`, computed by upstream just before);
  probe / analysis / draw
           replaces utils.read_embeds so each stored X[a_last:] is padded back to full length with zero
           rows in front, using special_positions from {split}_processed.data. The zero rows are never
           indexed, so every probe input is bit-identical to upstream's.

Usage: python compact_shim.py <upstream_dir> {extract|probe|analysis|draw} <upstream script args...>
"""
import json
import os
import runpy
import sys

import numpy as np

up, mode, rest = sys.argv[1], sys.argv[2], sys.argv[3:]
src = os.path.join(os.path.abspath(up), "src")
sys.path.insert(0, src)
script = {"extract": "get_embeds.py", "probe": "prober.py", "analysis": "analysis.py", "draw": "draw.py"}[mode]


class _NpProxy:
    """numpy, except save() trims to the positions upstream reads."""

    def __getattr__(self, name):
        return getattr(np, name)

    @staticmethod
    def save(file, arr, *a, **k):
        sp = sys._getframe(1).f_locals["special_positions"]
        assert len(sp) == 5 and arr.shape[0] == sp[4] + 1, (sp, arr.shape)
        return np.save(file, arr[sp[1]:], *a, **k)


if mode == "extract":
    g = runpy.run_path(os.path.join(src, script), run_name="numprobe_get_embeds")  # defines functions only
    g["main"].__globals__["np"] = _NpProxy()
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--data_path', type=str, default='./data/raw.jsonl')
    p.add_argument('--output_path', type=str, default='./data/embeddings')
    p.add_argument('--model_path', type=str, default='/data/public/models/llama2/Llama-2-7b-hf')
    p.add_argument('--max_new_tokens', type=int, default=30)
    p.add_argument('--num_layers', type=int, default=32)
    p.add_argument('--save_embeds', action='store_true')
    args = p.parse_args(rest)  # same parser as upstream's __main__ block
    print(args)
    g["main"](args)
else:
    import utils
    _offsets = {}

    def read_embeds(args, num_examples, split, layer):
        key = (args.data_path, split)
        if key not in _offsets:
            with open(os.path.join(args.data_path, f"{split}_processed.data"), encoding="utf-8") as fh:
                _offsets[key] = [json.loads(l)["special_positions"] for l in fh]
        sps = _offsets[key]
        full_path = os.path.join(args.data_path, '%s_layer_%d.embeds' % (split, layer + 1))  # as upstream
        out = []
        with open(full_path, 'rb') as fin:
            for i in range(num_examples):
                Xc = np.load(fin)
                sp = sps[i]
                assert Xc.shape[0] == sp[4] + 1 - sp[1], (i, sp, Xc.shape)
                X = np.zeros((sp[4] + 1, Xc.shape[1]), dtype=Xc.dtype)
                X[sp[1]:] = Xc
                out.append(X)
        return out

    utils.read_embeds = read_embeds
    sys.argv = [os.path.join(src, script)] + rest
    runpy.run_path(os.path.join(src, script), run_name="__main__")
