"""Rebuild Table 1 / Fig 4 cells from the upstream result files (no upstream script does this).

Reads, per model, the files written by upstream src/train_probe.py and src/verbalization.py:
  results/<model>/<dataset>/classification/last_token/{val,test}_results.json   (one dict per layer)
  verbalization-test/<model>/<dataset>.jsonl   (first line = summary with overall_accuracy)

Table 1 never states its layer. We report every candidate rule side by side so the
comparison with the paper can be made without picking one after seeing the numbers:
  test_at_best_val  test accuracy of the layer with the highest val accuracy (first index on ties).
                    This is the rule notebooks/error_analysis_probes.ipynb (cell 9) uses for its
                    "cls results" printout; our working hypothesis for Table 1.
  test_max          max test accuracy over layers (oracle)
  test_last         test accuracy of the last layer
Fig 4 is the val accuracy curve of the same probe (notebooks/draw_figures.ipynb, SPLIT='val').

Usage: table1_from_results.py --results_dir R --verbalization_dir V --models Name:L [Name:L ...]
       [--dataset int_sci_compare] [--out table1.csv] [--fig4_out fig4.csv]
"""
import argparse
import csv
import json
from pathlib import Path


def load(p):
    return json.loads(Path(p).read_text()) if Path(p).exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", required=True)
    ap.add_argument("--verbalization_dir", required=True)
    ap.add_argument("--models", nargs="+", required=True, help="name:num_layers")
    ap.add_argument("--dataset", default="int_sci_compare")
    ap.add_argument("--probe", default="last_token")
    ap.add_argument("--out", default="table1_summary.csv")
    ap.add_argument("--fig4_out", default=None)
    a = ap.parse_args()

    rows, fig4 = [], []
    for spec in a.models:
        name, nl = spec.rsplit(":", 1)
        nl = int(nl)
        base = Path(a.results_dir) / name / a.dataset / "classification" / a.probe
        val, test = load(base / "val_results.json"), load(base / "test_results.json")
        row = dict(model=name, dataset=a.dataset, probe=a.probe, num_layers=nl)
        if val and test:
            va = [r["val_acc"] for r in val]
            te = [r["test_acc"] for r in test]
            best = max(range(len(va)), key=lambda i: va[i])
            tmax = max(range(len(te)), key=lambda i: te[i])
            row.update(best_val_layer=best, best_val_acc=va[best], test_at_best_val=te[best],
                       test_max=te[tmax], test_max_layer=tmax, test_last=te[-1])
            for i, v in enumerate(va):
                fig4.append(dict(model=name, layer=i, depth=round(i / (nl - 1), 4), val_acc=v, test_acc=te[i]))
        verb = Path(a.verbalization_dir) / name / f"{a.dataset}.jsonl"
        if verb.exists():
            s = json.loads(verb.read_text().splitlines()[0])
            row.update(verbalization_acc=s["overall_accuracy"], verbalization_n=s["total_samples"])
        rows.append(row)
        print(json.dumps(row))

    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    if a.fig4_out and fig4:
        with open(a.fig4_out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(fig4[0]))
            w.writeheader()
            w.writerows(fig4)


if __name__ == "__main__":
    main()
