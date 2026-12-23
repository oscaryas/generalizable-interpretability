"""Turn upstream analysis.py outputs into long-format Fig 2/3 rows.

Applies exactly the row filter of upstream src/draw.py::draw_main_results:
  a         -> rows whose token is '<n1>' (last digit of a)
  b         -> rows whose token is '<n2>' (last digit of b)
  predicted -> the last position of every layer (the row before the next layer's '<n1>', plus the final row)
and layer_depth = layer / num_layers, where upstream layer 0 is hidden_states[1] (first block output).

Usage: python fig2_rows.py <figures_root> <model_dir_name> <num_layers> <out.csv> [model_label]
  <figures_root>/<model_dir_name>/ridge/{a,b,predicted}/results.json must exist.
"""
import csv
import json
import os
import sys

root, mdir, n_layers, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
label = sys.argv[5] if len(sys.argv) > 5 else mdir

rows = []
for target in ["a", "b", "predicted"]:
    with open(os.path.join(root, mdir, "ridge", target, "results.json"), encoding="utf-8") as fh:
        js = json.load(fh)
    n = len(js["layer"])
    for i in range(n):
        if target == "a" and js["token"][i] != "<n1>":
            continue
        if target == "b" and js["token"][i] != "<n2>":
            continue
        if target == "predicted" and i != n - 1 and js["token"][i + 1] != "<n1>":
            continue
        for metric in ["pearson", "r2", "accuracy", "mse"]:
            rows.append(dict(model=label, target=target, layer=js["layer"][i], position=js["position"][i],
                             token=js["token"][i], layer_depth=js["layer"][i] / n_layers,
                             metric=metric, value=js[metric][i]))

with open(out, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"wrote {len(rows)} rows to {out}")
