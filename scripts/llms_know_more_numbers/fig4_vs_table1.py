"""Compare the digitized Fig 4 val-accuracy curves with the Table 1 probing column.

Fig 4 plots val accuracy per layer (notebooks/draw_figures.ipynb uses SPLIT='val');
Table 1 reports held-out (test) accuracy at an unstated layer. This prints, per model,
the Fig 4 argmax layer and value, the last layer, and the Table 1 cell, so the
layer rule can be narrowed before any GPU run. Fig 4 values are digitized (approximate).

Usage: fig4_vs_table1.py <targets_csv> <out_csv>
"""
import csv
import sys
from collections import defaultdict

rows = list(csv.DictReader(open(sys.argv[1])))
alias = {"Llama-2-7b-hf": "Llama-2-7b", "OLMo-2-1124-7B-Instruct": "OLMo-2-1124-7B"}
t1 = {r["model"]: float(r["value"]) for r in rows if r["figure"] == "Table 1" and r["metric"] == "probing_acc_pct"}
f4 = defaultdict(list)
for r in rows:
    if r["figure"] == "Fig 4":
        f4[r["model"]].append((int(r["x"]), 100 * float(r["value"])))
out = []
for m, v in f4.items():
    v.sort()
    best = max(v, key=lambda x: x[1])
    t = t1.get(alias.get(m, m))
    out.append(dict(model=m, n_layers=len(v), fig4_argmax_layer=best[0], fig4_max_val_pct=round(best[1], 2),
                    fig4_last_val_pct=round(v[-1][1], 2), table1_probing_pct=t,
                    table1_minus_fig4_max=round(t - best[1], 2) if t is not None else None,
                    layers_within_0p5pp_of_table1=";".join(str(l) for l, a in v if t is not None and abs(a - t) <= 0.5)))
    print(out[-1])
with open(sys.argv[2], "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
