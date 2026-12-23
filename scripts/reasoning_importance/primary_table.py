"""Print the primary-cell table (paper / rerun / delta) for all model x dataset cells, and
write primary_cells.csv in long format (group Paper / Baseline / Diagnostic).

Usage: python3 -I scripts/reasoning_importance/primary_table.py <results_dir>
"""

import csv
import sys

D = sys.argv[1]
b = {(r["model"], r["dataset"], r["config"]): r for r in csv.DictReader(open(f"{D}/baseline_replication_all.csv"))}
lp = {(r["model"], r["dataset"], r["config"]): r for r in csv.DictReader(open(f"{D}/diagnostic_leftpad_noctx_all.csv"))}
S = {"gpt-oss-20b": "GPT-OSS", "DeepSeek-R1-Distill-Qwen-1.5B": "DS-1.5", "DeepSeek-R1-Distill-Qwen-7B": "DS-7",
     "DeepSeek-R1-Distill-Qwen-14B": "DS-14", "Olmo-3-7B-Think": "Olmo3"}
C = ["Context, All Layers, LW-MLP (h=128)", "Context, All Layers, Linear", "No Context, All Layers, LW-MLP (h=128)"]
long = []
for ds in ["harp-standard", "math-500"]:
    for m in S:
        cells = []
        for c in C:
            r = b.get((m, ds, c))
            cells.append(f"{r['paper_mean']} / **{float(r['replication_mean']):.1f} ± {float(r['replication_std']):.1f}** "
                         f"({float(r['delta_vs_paper']):+.1f})" if r else "not run")
            if r:
                long.append(dict(group="Baseline", model=m, dataset=ds, setting=c, metric="best_eval_accuracy_pct",
                                 value=r["replication_mean"], sd=r["replication_std"], paper=r["paper_mean"],
                                 released_file=r["released_file_mean"], n_eval=r["n_eval"]))
        q = lp.get((m, ds, C[2]))
        if q:
            long.append(dict(group="Diagnostic (left padding)", model=m, dataset=ds, setting=C[2],
                             metric="best_eval_accuracy_pct", value=q["replication_mean"], sd=q["replication_std"],
                             paper=q["paper_mean"], released_file=q["released_file_mean"], n_eval=q["n_eval"]))
        cells.append(f"{float(q['replication_mean']):.1f} ± {float(q['replication_std']):.1f} ({float(q['delta_vs_paper']):+.1f})"
                     if q else ("n/a" if "DeepSeek" not in m else "not run"))
        n = b.get((m, ds, C[0]))
        print(f"| {'HARP' if ds.startswith('harp') else 'MATH-500'} | {S[m]} | " + " | ".join(cells) +
              f" | {n['n_eval'] if n else '–'} |")
for c in C:
    d = [float(r["delta_vs_paper"]) for k, r in b.items() if k[2] == c]
    print(c, "n", len(d), "mean|d|", round(sum(map(abs, d)) / len(d), 2), "max|d|", round(max(map(abs, d)), 2),
          "signed", [round(x, 1) for x in d])
d = [float(r["delta_vs_paper"]) for k, r in lp.items() if k[2] == C[2]]
print("leftpad noctx LW-MLP", [round(x, 1) for x in d])
with open(f"{D}/primary_cells.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(long[0]))
    w.writeheader()
    w.writerows(long)
