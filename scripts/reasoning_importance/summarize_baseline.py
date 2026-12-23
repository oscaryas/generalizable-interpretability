"""Aggregate per-seed baseline accuracies (run_probe_baseline.py train) and compare each
config with the paper (Tables 2-3) and with the authors' released score file.

Usage: python3 -I scripts/reasoning_importance/summarize_baseline.py <baseline_csv> <released_scores_vs_paper.csv> <out_csv>
"""

import csv
import statistics
import sys
from collections import defaultdict

base_csv, ref_csv, out_csv = sys.argv[1:4]
per = defaultdict(list)
meta = {}
for r in csv.DictReader(open(base_csv)):
    k = (r["model"], r["dataset"], r["config"])
    per[k].append(float(r["best_eval_acc"]))
    meta[k] = r["n_eval"]
ref = {(r["model"], r["dataset"], r["config"]): r for r in csv.DictReader(open(ref_csv))}
rows = []
for k, accs in per.items():
    m, s = 100 * statistics.mean(accs), 100 * statistics.pstdev(accs)
    rf = ref[k]
    rows.append(dict(group="Baseline", model=k[0], dataset=k[1], config=k[2], metric="best_eval_accuracy_pct",
                     n_seeds=len(accs), n_eval=meta[k], replication_mean=round(m, 2), replication_std=round(s, 2),
                     paper_mean=float(rf["paper_mean_pct"]), paper_std=float(rf["paper_std_pct"]),
                     released_file_mean=float(rf["released_mean_pct"]),
                     delta_vs_paper=round(m - float(rf["paper_mean_pct"]), 2),
                     delta_vs_released_file=round(m - float(rf["released_mean_pct"]), 2)))
with open(out_csv, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(f"| {r['config']} | {r['paper_mean']:.1f} ± {r['paper_std']:.1f} | {r['released_file_mean']:.1f} | "
          f"{r['replication_mean']:.1f} ± {r['replication_std']:.1f} | {r['delta_vs_paper']:+.1f} | {r['delta_vs_released_file']:+.1f} |")
d = [abs(r["delta_vs_paper"]) for r in rows]
print(f"mean |d| vs paper {statistics.mean(d):.2f} pp, max {max(d):.2f}")
