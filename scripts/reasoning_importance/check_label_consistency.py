"""Check whether the released probe scores (March 2026 files) were computed on the
same label set as the released step labels (May 2026 pruning files).

For a balanced 80/20 split, n_eval = ceil(0.2 * 2 * min(n_removable, n_nonremovable)),
and every released accuracy must be k / n_eval for an integer k. We find the eval-set
sizes consistent with each released score set and compare them with the size the
released labels imply.

Usage:
  python3 -I scripts/reasoning_importance/check_label_consistency.py <label_counts.json> <extracted_results_dir> <out_csv>
where <label_counts.json> maps "<model>|<dataset>" -> [n_removable, n_nonremovable]
(produced by running the authors' train_removability_classifier.py --only-statistics).
"""

import csv
import json
import math
import sys
from pathlib import Path


def consistent_sizes(accs, lo=20, hi=20000, tol=1e-9):
    return [n for n in range(lo, hi) if all(abs(a * n - round(a * n)) < tol * n for a in accs)]


def main():
    counts = json.loads(Path(sys.argv[1]).read_text())
    res_dir, out_csv = Path(sys.argv[2]), Path(sys.argv[3])
    rows = []
    for key, (n_rem, n_non) in counts.items():
        model, ds = key.split("|")
        scores = json.loads((res_dir / model / "classifiers" / f"{ds}_classifier_experiment_scores.json").read_text())[0]
        expected = {}
        for ctx in ("ctx", "noctx"):
            accs = [v for k, v in scores.items() if f"_{ctx}_" in k and v is not None]
            sizes = consistent_sizes(accs)
            expected[ctx] = sizes[0] if sizes else None
        n_eval_labels = math.ceil(0.2 * 2 * min(n_rem, n_non))
        rows.append(dict(model=model, dataset=ds, released_labels_removable=n_rem,
                         released_labels_nonremovable=n_non, n_eval_implied_by_labels=n_eval_labels,
                         n_eval_implied_by_scores_ctx=expected["ctx"],
                         n_eval_implied_by_scores_noctx=expected["noctx"],
                         consistent=expected["ctx"] == n_eval_labels))
    with out_csv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
