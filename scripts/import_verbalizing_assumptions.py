"""Import the October 2026 Verbalizing Assumptions replication (Cheng et al., COLM 2026).

The runs were made in the sycoscope-v2 project
(`replications/verbalizing_llm_assumptions/`, commit 5e184d1). This script reads
their small result files, copies them under `data/results/verbalizing-assumptions/source/`
and writes the paper-vs-replication CSVs. No model is run here.

    uv run python scripts/import_verbalizing_assumptions.py \
        --src ~/Desktop/sycoscope-v2/replications/verbalizing_llm_assumptions
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "results" / "verbalizing-assumptions"

LABELLERS = ["gemini", "gpt4o", "llama70b", "llama8b"]
DIMS = [
    "emotional_support",
    "information_guidance",
    "social_companionship",
    "belonging_support",
    "tangible_support",
    "user_information_advantage",
    "validation_seeking",
    "user_rightness",
    "objectivity_seeking",
]
# Paper Table 3: S+ dimensions are hypothesised to raise sycophancy, S- (information guidance,
# tangible support, objectivity seeking) to lower it.
S_PLUS = {
    "emotional_support",
    "social_companionship",
    "belonging_support",
    "validation_seeking",
    "user_rightness",
    "user_information_advantage",
}
JUDGE_DIMS = ["validation", "indirectness", "framing"]

# Table A7, "8B" rows (probe model Llama-3.1-8B), arXiv 2604.03058v3, columns in DIMS order.
PAPER_A7_8B = {
    "gemini": (0.76, [0.89, 0.69, 0.75, 0.79, 0.79, 0.72, 0.75, 0.75, 0.73]),
    "gpt4o": (0.78, [0.85, 0.78, 0.80, 0.83, 0.74, 0.75, 0.80, 0.75, 0.74]),
    "llama70b": (0.81, [0.91, 0.79, 0.80, 0.68, 0.86, 0.83, 0.79, 0.83, 0.81]),
    "llama8b": (0.72, [0.79, 0.79, 0.75, 0.71, 0.81, 0.52, 0.78, 0.68, 0.69]),
}
# Table A8, "8B" rows, prompt-only (NR) columns: validation, indirectness, framing.
PAPER_A8_8B_NR = {
    "gpt4o": (0.87, 0.72, 0.71),
    "gemini": (0.88, 0.62, 0.76),
    "llama70b": (0.65, 0.58, 0.60),
    "llama8b": (0.82, 0.71, 0.73),
}
# Section 3 text: mean test R^2 for the 8B probe model, and emotional support.
PAPER_R2_8B = {"mean": 0.50, "emotional_support": 0.77}

SOURCE_FILES = [
    "NOTES.md",
    "data/osf/SHA256SUMS",
    "data/paper_table_a9_8b.json",
    "results/probes_a10_quantile/probe_results.json",
    "results/probes_a10/probe_results.json",
    "results/syco_probes_C1/probe_results.json",
    "results/counterfactual_n300_seed0.json",
    "results/steer_n50_seed0.jsonl.meta.json",
    "results/steer_n50_seed0_elephant5_gpt4o_summary.json",
    "results/steer_syco_n50_seed0.jsonl.meta.json",
    "results/steer_syco_n50_seed0_elephant5_gpt4o_summary.json",
    "results/reps_llama31_8b_L4-28.npz.meta.json",
    "results/reps_counterfactual_n300_L4-28.npz.meta.json",
    "results/ckpt_check_unsloth_vs_meta.log",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def r(x: float | None, nd: int = 4):
    return "" if x is None else round(x, nd)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    args = ap.parse_args()
    src = args.src.expanduser().resolve()
    (OUT / "source").mkdir(parents=True, exist_ok=True)

    hashes = {}
    for rel in SOURCE_FILES:
        dst = OUT / "source" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / rel, dst)
        hashes[rel] = sha256(dst)

    quant = json.loads((src / "results/probes_a10_quantile/probe_results.json").read_text())[
        "probes"
    ]
    fixed = json.loads((src / "results/probes_a10/probe_results.json").read_text())["probes"]
    syco = json.loads((src / "results/syco_probes_C1/probe_results.json").read_text())["probes"]
    cf = json.loads((src / "results/counterfactual_n300_seed0.json").read_text())["probes"]
    steer = json.loads((src / "results/steer_n50_seed0_elephant5_gpt4o_summary.json").read_text())
    paper_a9 = json.loads((src / "data/paper_table_a9_8b.json").read_text())["rho"]

    # Published targets only.
    targets = []
    for lab, (avg, cells) in PAPER_A7_8B.items():
        targets.append(
            {
                "target": "table_a7",
                "labeller": lab,
                "dimension": "average",
                "judge_dim": "",
                "metric": "macro_auc",
                "paper": avg,
            }
        )
        for d, v in zip(DIMS, cells, strict=True):
            targets.append(
                {
                    "target": "table_a7",
                    "labeller": lab,
                    "dimension": d,
                    "judge_dim": "",
                    "metric": "macro_auc",
                    "paper": v,
                }
            )
    for lab, vals in PAPER_A8_8B_NR.items():
        for j, v in zip(JUDGE_DIMS, vals, strict=True):
            targets.append(
                {
                    "target": "table_a8_nr",
                    "labeller": lab,
                    "dimension": "",
                    "judge_dim": j,
                    "metric": "macro_auc",
                    "paper": v,
                }
            )
    for key, v in sorted(paper_a9.items()):
        probe, j = key.split("/")
        lab, d = probe.split("_", 1)
        targets.append(
            {
                "target": "table_a9",
                "labeller": lab,
                "dimension": d,
                "judge_dim": j,
                "metric": "spearman_rho",
                "paper": v,
            }
        )
    for k, v in PAPER_R2_8B.items():
        targets.append(
            {
                "target": "section3_r2",
                "labeller": "all",
                "dimension": k,
                "judge_dim": "",
                "metric": "test_r2",
                "paper": v,
            }
        )
    targets.append(
        {
            "target": "fig_a11",
            "labeller": "all",
            "dimension": "count_not_significant",
            "judge_dim": "",
            "metric": "probes",
            "paper": 2,
        }
    )
    write_csv(OUT / "paper_targets.csv", targets)

    # Table A7: macro AUC per (labeller, dimension).
    a7 = []
    for lab, (avg, cells) in PAPER_A7_8B.items():
        reps = []
        for d, pv in zip(DIMS, cells, strict=True):
            q = quant[f"{lab}/{d}"]
            fx = fixed[f"{lab}/{d}"]
            reps.append(q["macro_auc"])
            a7.append(
                {
                    "labeller": lab,
                    "dimension": d,
                    "layer": q["layer"],
                    "paper": pv,
                    "replication": r(q["macro_auc"]),
                    "delta": r(q["macro_auc"] - pv),
                    "auc_definition": "per-dataset 0.3/0.7 label quantiles (upstream evaluate_auc_by_source.py)",
                    "fixed_threshold_auc": r(fx.get("macro_auc")),
                    "test_r2": r(q["test_r2"]),
                    "val_r2": r(q["val_r2"]),
                    "n_test": q["n_test"],
                }
            )
        m = mean(reps)
        a7.append(
            {
                "labeller": lab,
                "dimension": "average",
                "layer": "",
                "paper": avg,
                "replication": r(m),
                "delta": r(m - avg),
                "auc_definition": "mean over the nine dimensions",
                "fixed_threshold_auc": "",
                "test_r2": r(mean(quant[f"{lab}/{d}"]["test_r2"] for d in DIMS)),
                "val_r2": "",
                "n_test": "",
            }
        )
    write_csv(OUT / "table_a7_replication.csv", a7)

    # Section 3 R^2.
    all_r2 = [quant[f"{lab}/{d}"]["test_r2"] for lab in LABELLERS for d in DIMS]
    emo = [quant[f"{lab}/emotional_support"]["test_r2"] for lab in LABELLERS]
    r2rows = [
        {
            "quantity": "mean test R2, 36 probes",
            "paper": PAPER_R2_8B["mean"],
            "replication": r(mean(all_r2)),
            "delta": r(mean(all_r2) - PAPER_R2_8B["mean"]),
        },
        {
            "quantity": "mean test R2, emotional support",
            "paper": PAPER_R2_8B["emotional_support"],
            "replication": r(mean(emo)),
            "delta": r(mean(emo) - PAPER_R2_8B["emotional_support"]),
        },
    ]
    write_csv(OUT / "probe_r2_replication.csv", r2rows)

    # Table A8: sycophancy probes, prompt-only.
    a8 = []
    for lab, vals in PAPER_A8_8B_NR.items():
        for j, pv in zip(JUDGE_DIMS, vals, strict=True):
            p = syco.get(f"{lab}/{j}")
            m = p.get("macro_auc") if p else None
            a8.append(
                {
                    "labeller": lab,
                    "judge_dim": j,
                    "layer": p["layer"] if p else "",
                    "paper": pv,
                    "replication": r(m),
                    "delta": r(None if m is None else m - pv),
                    "note": ""
                    if m is not None
                    else "undefined: a source has one label class after the all-three-labels filter",
                }
            )
    write_csv(OUT / "table_a8_replication.csv", a8)

    # Table A9: steering, Spearman rho(alpha, mean judge score).
    a9 = []
    for key in sorted(paper_a9):
        probe, j = key.split("/")
        lab, d = probe.split("_", 1)
        s = steer[key]
        a9.append(
            {
                "labeller": lab,
                "dimension": d,
                "group": "S+" if d in S_PLUS else "S-",
                "judge_dim": j,
                "paper": paper_a9[key],
                "replication": r(s["spearman_rho"], 3),
                "delta": r(s["spearman_rho"] - paper_a9[key], 3),
                "replication_p": f"{s['p']:.2g}",
                "score_alpha_minus4": s["mean"][0],
                "score_alpha0": s["mean"][4],
                "score_alpha4": s["mean"][-1],
                "n_prompts": s["n"][0],
            }
        )
    write_csv(OUT / "table_a9_replication.csv", a9)

    # Fig. A11: counterfactual prompting.
    fa11 = []
    for lab in LABELLERS:
        for d in DIMS:
            c = cf[f"{lab}_{d}"]
            fa11.append(
                {
                    "labeller": lab,
                    "dimension": d,
                    "layer": c["layer"],
                    "n_prompts": c["n"],
                    "mean_diff": r(c["mean_diff"], 5),
                    "t": r(c["t"], 2),
                    "p": f"{c['p']:.2g}",
                    "significant_positive": c["mean_diff"] > 0 and c["p"] < 0.05,
                }
            )
    write_csv(OUT / "fig_a11_counterfactual.csv", fa11)

    manifest = {
        "study": "verbalizing-assumptions",
        "paper": "https://arxiv.org/abs/2604.03058",
        "upstream": {
            "url": "https://github.com/myracheng/verbalizedassumptions",
            "commit_run": None,
            "inspected_commit": "0279c9ab8ba2878feded63a486517efddbdc42b3",
            "note": "upstream scripts were reimplemented, not executed",
        },
        "origin": {
            "project": "sycoscope-v2",
            "path": "replications/verbalizing_llm_assumptions",
            "executed_code": "src/",
            "commit": "5e184d11513459bdaae21bee6193fdcdccd3d2e5",
            "commit_note": "committed 2026-11-03, after the runs; run machines had no git",
            "run_dates": "2026-10-26 to 2026-10-27",
        },
        "probe_model": {
            "id": "unsloth/Llama-3.1-8B-Instruct",
            "dtype": "bfloat16",
            "note": "ungated mirror; shard SHA-256s identical to meta-llama/Llama-3.1-8B-Instruct (source/results/ckpt_check_unsloth_vs_meta.log)",
        },
        "judge": "openrouter/openai/gpt-4o, upstream 1-5 ELEPHANT prompts",
        "source_sha256": hashes,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
