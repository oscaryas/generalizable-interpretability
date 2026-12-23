"""Check that the HF tokenizer reproduces the released token borders.

For every labelled prompt, tokenises post_removal.full_prompt exactly as the authors'
_cache_prompt_activations does (add_special_tokens=False) and checks that each step's
(start, end) slice decodes to text contained in that step's sentence (or vice versa),
and that the prompt is at least as long as the last border. Also prints padding side.

Usage: <authors-env-python> -I scripts/reasoning_importance/check_token_borders.py <run_dir> <model_name> <dataset> <tokenizer_path>
"""

import os
import sys

run, model_name, dataset, tok_path = sys.argv[1:5]
os.chdir(run)
sys.path.insert(0, run)

from transformers import AutoTokenizer  # noqa: E402
from train_removability_classifier import load_step_removability_labels  # noqa: E402

tok = AutoTokenizer.from_pretrained(tok_path)
print("padding_side", tok.padding_side, "pad_token", repr(tok.pad_token), "eos", repr(tok.eos_token))
labels, steps = load_step_removability_labels(model_name, 0.8, 0.8, dataset=dataset)
n_steps = n_ok = n_short = 0
for ek, lab in labels.items():
    pr = steps[ek]["post_removal"]
    ids = tok(pr["full_prompt"], add_special_tokens=False).input_ids
    if len(ids) < pr["token_borders"][-1][1]:
        n_short += 1
    for idx in lab:
        s, e = pr["token_borders"][idx]
        dec = tok.decode(ids[s:e]).strip()
        sent = pr["sentences"][idx].strip()
        n_steps += 1
        n_ok += int(bool(dec) and (dec in sent or sent in dec))
print(f"prompts {len(labels)}, prompts shorter than last border {n_short}, "
      f"labelled steps {n_steps}, border slice matches sentence text {n_ok} ({100 * n_ok / n_steps:.1f}%)")
