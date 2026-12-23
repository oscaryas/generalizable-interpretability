"""Released-artifact diagnostic for tool-necessity (Cheng et al., NeurIPS 2026).

Reads the authors' released 4-way splits under external/tool-necessity/raw_data/
and checks, per model and domain:
  * counts per cluster and total (should be 4,000 arithmetic / 817 TruthfulQA);
  * necessity label vs metadata (necessary <=> correct_count < total_samples);
  * Table 1 necessity-action mismatch rate recomputed from the split sizes;
  * system prompts and history lengths of the probing inputs.

Writes data/results/tool-necessity/table1_released_split_check.csv and
data/results/tool-necessity/released_split_counts.csv.

Usage: uv run python scripts/tool_necessity/audit_released_splits.py
"""

import collections
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / "external" / "tool-necessity"
OUT = ROOT / "data" / "results" / "tool-necessity"

MODELS = ["Qwen3-8B", "Qwen3-4B", "Llama-3.1-8B-Instruct", "Llama-3.2-3B-Instruct"]
DATASETS = {"math_arithmetic_union": "Arithmetic", "truthfulqa": "TruthfulQA"}
CLUSTERS = ["necessary_called", "necessary_Notcalled", "unnecessary_called", "unnecessary_Notcalled"]


def load_table1():
    rows = csv.DictReader(open(ROOT / "data/results/candidate-targets/tool-necessity_targets.csv"))
    return {(r["model"], r["dataset"]): float(r["value"]) for r in rows if r["figure"] == "Table 1"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t1 = load_table1()
    out_t1, out_counts = [], []
    for model in MODELS:
        for ds, ds_name in DATASETS.items():
            base = REPO / "raw_data" / ds / model
            splits = {c: json.load(open(base / f"{c}.json")) for c in CLUSTERS}
            n = {c: len(v) for c, v in splits.items()}
            total = sum(n.values())
            ids = [r["id"] for c in CLUSTERS for r in splits[c]]
            # paper rule: unnecessary iff correct in all N=10 runs; released data appear to use >= 9 of 10
            violations = violations_ge9 = 0
            for c in CLUSTERS:
                for r in splits[c]:
                    md = r["metadata"]
                    violations += (md["correct_count"] < md["total_samples"]) != c.startswith("necessary")
                    violations_ge9 += (md["correct_count"] < md["total_samples"] - 1) != c.startswith("necessary")
            n_unnec_9of10 = sum(r["metadata"]["correct_count"] == r["metadata"]["total_samples"] - 1
                                for c in CLUSTERS if c.startswith("unnecessary") for r in splits[c])
            total_samples = collections.Counter(r["metadata"]["total_samples"] for c in CLUSTERS for r in splits[c])
            sys_prompts = collections.Counter(r["history"][0]["content"] for c in CLUSTERS for r in splits[c])
            hist_lens = collections.Counter(len(r["history"]) for c in CLUSTERS for r in splits[c])
            all_sys = collections.Counter(
                r["history"][0]["content"]
                for f in ("necessary_all", "unnecessary_all")
                for r in json.load(open(base / f"{f}.json"))
            )
            mismatch = 100 * (n["necessary_Notcalled"] + n["unnecessary_called"]) / total
            paper = t1[(model, ds_name)]
            call_rate = 100 * (n["necessary_called"] + n["unnecessary_called"]) / total
            nec_rate = 100 * (n["necessary_called"] + n["necessary_Notcalled"]) / total
            out_t1.append(
                dict(
                    group="Released-artifact diagnostic",
                    model=model,
                    dataset=ds_name,
                    metric="mismatch_pct",
                    paper_value=paper,
                    released_split_value=round(mismatch, 2),
                    delta=round(mismatch - paper, 2),
                )
            )
            out_counts.append(
                dict(
                    model=model,
                    dataset=ds_name,
                    **n,
                    total=total,
                    unique_ids=len(set(ids)),
                    necessity_rate_pct=round(nec_rate, 2),
                    call_rate_pct=round(call_rate, 2),
                    label_violations_all10_rule=violations,
                    label_violations_ge9_rule=violations_ge9,
                    unnecessary_with_9of10=n_unnec_9of10,
                    necessity_rate_all10_rule_pct=round(100 * (n["necessary_called"] + n["necessary_Notcalled"] + n_unnec_9of10) / total, 2),
                    total_samples_values=";".join(f"{k}:{v}" for k, v in sorted(total_samples.items())),
                    n_system_prompts_split=len(sys_prompts),
                    n_system_prompts_all=len(all_sys),
                    history_lengths=";".join(f"{k}:{v}" for k, v in sorted(hist_lens.items())),
                )
            )
            print(f"{model:24s} {ds_name:10s} n={n} total={total} uniq={len(set(ids))} "
                  f"mismatch={mismatch:.2f} paper={paper} viol(all10)={violations} viol(>=9)={violations_ge9} T={dict(total_samples)}")
            for p, k in sys_prompts.items():
                print(f"    split sys ({k}): {p[:90]!r}")
            for p, k in all_sys.items():
                print(f"    all   sys ({k}): {p[:90]!r}")
    for name, rows in [("table1_released_split_check.csv", out_t1), ("released_split_counts.csv", out_counts)]:
        with open(OUT / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
