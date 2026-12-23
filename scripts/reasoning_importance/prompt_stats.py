"""Token-length statistics of the full-context prompts that the probe stage must
forward through the model (one forward pass per unique labelled prompt).

Usage: <authors-env-python> -I scripts/reasoning_importance/prompt_stats.py <run_dir> <model_name> <dataset>
"""

import os
import sys

run, model_name, dataset = sys.argv[1:4]
os.chdir(run)
sys.path.insert(0, run)

import numpy as np  # noqa: E402
from train_removability_classifier import get_removable_nonremovable_lists, load_step_removability_labels  # noqa: E402

labels, steps = load_step_removability_labels(model_name, 0.8, 0.8, dataset=dataset)
rem, non = get_removable_nonremovable_lists(labels, steps, context=True)
items = rem + non
lens = {}
for it in items:
    pr = steps[it["entry_key"]]["post_removal"]
    lens[it["entry_key"]] = pr["token_borders"][-1][1]
L = np.array(list(lens.values()))
print(f"{model_name} {dataset}: labelled steps {len(items)} (rem {len(rem)}, non {len(non)}), "
      f"unique prompts {len(lens)}, last-step token end: mean {L.mean():.0f}, median {np.median(L):.0f}, "
      f"max {L.max()}, total {L.sum()}")
