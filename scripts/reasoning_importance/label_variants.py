"""Search for the label-rule variant behind the released (March 2026) probe scores.

Rebuilds MATH-500 labels with the authors' own functions under each released
attribution-pruning variant (default and the suff/atnb ablation files), with and
without the prefix-length filter, and reports the implied eval-set size
n_eval = ceil(0.2 * 2 * min class). The target sizes come from
check_label_consistency.py (denominators of the released accuracies).

Usage: <authors-env-python> -I scripts/reasoning_importance/label_variants.py <run_dir>
where <run_dir> is the hashed copy of the upstream code with results/ beside it.
"""

import math
import os
import sys

run = sys.argv[1]
os.chdir(run)
sys.path.insert(0, run)

from loading_utils import load_attribution_pruning_results, load_generations, load_single_step_results  # noqa: E402
import removability_utils as ru  # noqa: E402

TARGET = {"DeepSeek-R1-Distill-Qwen-1.5B": 207, "DeepSeek-R1-Distill-Qwen-7B": 245,
          "DeepSeek-R1-Distill-Qwen-14B": 96, "Olmo-3-7B-Think": 639, "gpt-oss-20b": 528}
SUFFIXES = ["", "-suff0.8-atnb0.6", "-suff0.8-atnb0.9", "-suff0.8-atnb0.99", "-suff1.0-atnb0.8", "-suff1.0-atnb0.9"]

for m, tgt in TARGET.items():
    g, _ = load_generations(m, "math-500")
    s, _ = load_single_step_results(m, dataset="math-500")
    for suf in SUFFIXES:
        a, _ = load_attribution_pruning_results(m, dataset="math-500", suffix=suf)
        if not a:
            continue
        for lims in [(10, 200), None]:
            ru.VALID_PREFIX_SENT_LIMITS = lims
            lab = ru.extract_removable_nonremovable_entry_keys(g, a, s)
            r = sum(v for d in lab.values() for v in d.values())
            n = sum(1 for d in lab.values() for _ in d) - r
            ne = math.ceil(0.4 * min(r, n)) if lab else 0
            print(m, suf or "default", lims, len(lab), r, n, "n_eval", ne, "target", tgt, "MATCH" if ne == tgt else "")
