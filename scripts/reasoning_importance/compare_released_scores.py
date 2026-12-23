"""Released-artifact diagnostic: compare the authors' released probe scores
(results.tar.gz -> results/<model>/classifiers/<dataset>_classifier_experiment_scores.json)
against every cell of the paper's appendix Tables 2-3 (probe architecture search).

This re-reads the authors' own result files; it is not a rerun.

Usage (run with -I, the released files are untrusted data):
  python3 -I scripts/reasoning_importance/compare_released_scores.py \
      <extracted_results_dir> <arxiv_version.tex> <out_csv>
"""

import csv
import json
import re
import statistics
import sys
from pathlib import Path

MODELS = ["gpt-oss-20b", "DeepSeek-R1-Distill-Qwen-1.5B", "DeepSeek-R1-Distill-Qwen-7B",
          "DeepSeek-R1-Distill-Qwen-14B", "Olmo-3-7B-Think"]
SHORT = dict(zip(MODELS, ["GPT-OSS", "DS-1.5", "DS-7", "DS-14", "Olmo3"]))
TABLES = {"harp-standard": "tab:probe-arch-search-harp", "math-500": "tab:probe-arch-search-math500"}


def config_key(label: str) -> str:
    """Map a paper row label to the released summary key."""
    ctx = "ctx" if label.startswith("Context") else "noctx"
    arch = label.split("All Layers, ")[1]
    if arch == "Linear":
        a = "lin"
    elif arch == "LW-Linear":
        a = "lwlin"
    elif arch.startswith("LW-MLP"):
        h = re.search(r"h=(\d+)", arch).group(1)
        a = f"lwmlp_fh{h}_hd?"
    else:
        h, l = re.search(r"h=(\d+), L=(\d+)", arch).groups()
        a = f"mlp_hd{h}_ml{l}"
    return f"{ctx}_alllyr_{a}_lr0.0003"


def parse_table(tex: str, label: str):
    end = tex.index(r"\label{" + label + "}")
    start = tex.rindex(r"\begin{tabular}", 0, end)
    rows = {}
    for line in tex[start:end].splitlines():
        line = line.strip()
        if not (line.startswith("Context") or line.startswith("No Context")):
            continue
        cells = [c.strip() for c in line.rstrip("\\").split("&")]
        vals = []
        for c in cells[1:]:
            m = re.search(r"([\d.]+)\\%.*?pm ([\d.]+)", c)
            vals.append((float(m.group(1)), float(m.group(2))))
        rows[cells[0]] = vals
    return rows


def main():
    res_dir, tex_path, out_csv = map(Path, sys.argv[1:4])
    tex = tex_path.read_text()
    out = []
    for ds, label in TABLES.items():
        table = parse_table(tex, label)
        for m_idx, model in enumerate(MODELS):
            f = res_dir / model / "classifiers" / f"{ds}_classifier_experiment_scores.json"
            scores, summary = json.loads(f.read_text())[:2]
            for row_label, vals in table.items():
                key = config_key(row_label)
                p_mean, p_std = vals[m_idx]
                seeds = [scores.get(f"s{s}_{key}") for s in (42, 43, 44)]
                r = summary[key]
                out.append(dict(
                    dataset=ds, model=model, model_short=SHORT[model], config=row_label,
                    released_key=key, paper_mean_pct=p_mean, paper_std_pct=p_std,
                    released_mean_pct=round(100 * r["mean"], 3),
                    released_std_pct=round(100 * r["std"], 3),
                    released_seed_accs=";".join(f"{x:.6f}" for x in seeds),
                    delta_mean_pp=round(100 * r["mean"] - p_mean, 3),
                    n_seeds=r["n_seeds"],
                ))
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    deltas = [abs(r["delta_mean_pp"]) for r in out]
    print(f"cells={len(out)} mean|d|={statistics.mean(deltas):.3f}pp max|d|={max(deltas):.3f}pp")
    print("cells with |d| > 0.06pp (beyond rounding to 0.1):")
    for r in out:
        if abs(r["delta_mean_pp"]) > 0.06:
            print(f"  {r['dataset']:13s} {r['model_short']:7s} {r['config']:40s} paper {r['paper_mean_pct']}"
                  f"+-{r['paper_std_pct']} released {r['released_mean_pct']}+-{r['released_std_pct']}")


if __name__ == "__main__":
    main()
