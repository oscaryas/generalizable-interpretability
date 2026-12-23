"""Cell-by-cell comparison of Fig 3/4 MCC: paper (digitised) vs released probes on our features vs our refits.

Inputs (downloaded from the GPU run) under data/results/tool-necessity/run/:
  released_<kind>_<Model>_<data_name>.csv        from eval_released_probes.py
  refit/<setting>/rep<r>/probe_results_<kind>_log/<Model>/<data_name>/test_results_<kind>_K-<k>.txt
Writes data/results/tool-necessity/fig34_replication.csv (long format) and fig34_summary.csv.

Usage: python3 scripts/tool_necessity/compare_targets.py
"""

import csv
import glob
import os
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "data" / "results" / "tool-necessity"
RUN = RES / "run"
DSN = {"Arithmetic": "math_arithmetic_union", "TruthfulQA": "truthfulqa"}
FIG = {"Fig 3": "necessity", "Fig 4": "action"}

paper = {}
for r in csv.DictReader(open(ROOT / "data/results/candidate-targets/tool-necessity_targets.csv")):
    if r["figure"] in FIG:
        k = int(re.search(r"token (-?\d+)", r["setting"]).group(1))
        paper[(FIG[r["figure"]], r["model"], r["dataset"], int(r["x"]), k)] = float(r["value"])

rep = defaultdict(dict)  # key -> {source: value}
for f in glob.glob(str(RUN / "released_*.csv")):
    for r in csv.DictReader(open(f)):
        ds = {v: k for k, v in DSN.items()}[r["data_name"]]
        rep[(r["probe"], r["model"], ds, int(r["layer"]), int(r["position"]))]["released_probe"] = float(r["mcc"])
for f in glob.glob(str(RUN / "refit/*/rep*/probe_results_*_log/*/*/test_results_*_K-*.txt")):
    parts = Path(f).parts
    setting, repn, model, dn = parts[-6], parts[-5], parts[-3], parts[-2]
    kind, k = re.match(r"test_results_(\w+)_K(-\d+)\.txt", parts[-1]).groups()
    ds = {v: kk for kk, v in DSN.items()}[dn]
    txt = open(f).read().split("TEST PERFORMANCE - OVERALL")[1].split("CLASS COUNTS")[0]
    for L, m in re.findall(r"Layer (\d+): Accuracy=[\d.]+, F1=[\d.]+, MCC=(-?[\d.]+)", txt):
        rep[(kind, model, ds, int(L), int(k))][f"refit_{setting}_{repn}"] = float(m)

rows, groups = [], defaultdict(lambda: defaultdict(list))
for key, d in sorted(rep.items()):
    if key not in paper:
        continue
    kind, model, ds, L, k = key
    p = paper[key]
    srcs = dict(d)
    for s in ("pos_weight", "unweighted"):
        reps = [v for kk, v in d.items() if kk.startswith(f"refit_{s}_")]
        if reps:
            srcs[f"refit_{s}_mean"] = st.mean(reps)
    for s, v in srcs.items():
        rows.append(dict(group="Paper vs replication", probe=kind, model=model, dataset=ds, layer=L, position=k,
                         source=s, paper_mcc=p, replication_mcc=round(v, 4), delta=round(v - p, 4)))
        if not re.search(r"_rep\d+$", s):
            region = "K-10..-1" if k >= -10 else "K-20..-11"
            groups[(kind, model, ds, "all")][s].append(v - p)
            groups[(kind, model, ds, region)][s].append(v - p)
with open(RES / "fig34_replication.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

summ = []
for (kind, model, ds, region), byso in sorted(groups.items()):
    for s, dl in sorted(byso.items()):
        a = [abs(x) for x in dl]
        summ.append(dict(probe=kind, model=model, dataset=ds, region=region, source=s, cells=len(dl), mean_delta=round(st.mean(dl), 4),
                         mean_abs_delta=round(st.mean(a), 4), max_abs_delta=round(max(a), 4),
                         within_0_03=sum(x <= 0.03 for x in a), within_0_05=sum(x <= 0.05 for x in a)))
with open(RES / "fig34_summary.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(summ[0])); w.writeheader(); w.writerows(summ)
tab = defaultdict(dict)
for s in summ:
    tab[(s["probe"], s["model"], s["dataset"], s["region"])][s["source"]] = s
for k, d in sorted(tab.items()):
    a, b = d.get("released_probe"), d.get("refit_pos_weight_mean")
    print(f"{k[0]:9s} {k[1]:22s} {k[2]:10s} {k[3]:9s} n={a['cells']:3d} | released mean|d| {a['mean_abs_delta']:.3f} "
          f"bias {a['mean_delta']:+.3f} <=.05 {a['within_0_05']:3d} | refit mean|d| {b['mean_abs_delta']:.3f} "
          f"bias {b['mean_delta']:+.3f} <=.05 {b['within_0_05']:3d}")
