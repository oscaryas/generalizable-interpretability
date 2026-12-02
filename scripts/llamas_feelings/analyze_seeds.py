"""Seed sweep of the 36 Table 3 cells: seed 42 (bf16 rerun) plus seeds from run_seed_sweep.sh.

Usage: analyze_seeds.py <seed_results_dir>
Reads <dir>/<model-key>__t3seeds.csv and data/results/llamas-feelings/table3_bf16_rerun.csv (seed 42);
writes data/results/llamas-feelings/table3_seed_sweep.csv and prints the summary.
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/results/llamas-feelings"
INV = {"reduced_imdb": "imdb", "reduced_emotion": "emotion", "sst2": "sst2", "rotten_tomatoes": "rotten_tomatoes"}
KEY = ["model_key", "dataset", "layer", "pooling", "probe"]


def main(res: Path) -> None:
    s = pd.concat([pd.read_csv(f) for f in sorted(res.glob("*__t3seeds.csv"))], ignore_index=True)
    assert s["error"].isna().all(), "failed jobs in seed results"
    assert not s.duplicated(KEY + ["seed"]).any(), "duplicate seed cells"
    assert set(s["dataset"]) <= set(INV), "unmapped dataset"
    s["dataset"] = s["dataset"].map(INV)
    seeds = sorted(s["seed"].unique())
    p = s.pivot_table(index=KEY, columns="seed", values="test_accuracy").reset_index()
    p.columns = [c if isinstance(c, str) else f"seed_{c}" for c in p.columns]
    t = pd.read_csv(OUT / "table3_bf16_rerun.csv")
    m = t[KEY + ["row", "paper_accuracy", "bf16_accuracy"]].rename(columns={"bf16_accuracy": "seed_42"})
    m = m.merge(p, on=KEY, how="left", validate="one_to_one")
    cols = ["seed_42"] + [f"seed_{x}" for x in seeds]
    assert len(m) == 36 and m[cols].notna().all().all(), "expected 36 cells x all seeds"
    a = m[cols]
    m["n_seeds"] = len(cols)
    m["seed_min"], m["seed_max"], m["seed_mean"], m["seed_sd"] = a.min(1), a.max(1), a.mean(1), a.std(1)
    m["best_seed_abs_gap"] = a.sub(m["paper_accuracy"], axis=0).abs().min(1)
    m["mean_minus_paper"] = m["seed_mean"] - m["paper_accuracy"]
    m["paper_within_seed_range"] = (m["paper_accuracy"] >= m["seed_min"] - 5e-4) & (m["paper_accuracy"] <= m["seed_max"] + 5e-4)
    others = a.drop(columns="seed_42").sub(m["paper_accuracy"], axis=0).abs()
    m["seed42_exact_only"] = ((m["seed_42"] - m["paper_accuracy"]).abs() < 5e-5) & (others.min(1) >= 5e-5)
    m.sort_values(["model_key", "dataset", "row"]).to_csv(OUT / "table3_seed_sweep.csv", index=False)

    g = m["best_seed_abs_gap"]
    print(f"seeds {cols}; paper inside seed range: {m.paper_within_seed_range.sum()}/36; best seed within 0.001: "
          f"{(g <= 0.001).sum()}, within 0.01: {(g <= 0.01).sum()}; seed sd median {m.seed_sd.median():.4f}, "
          f"max {m.seed_sd.max():.4f}; seed 42 exact (4 dp) and no other seed: {m.seed42_exact_only.sum()}; "
          f"seed 42 exact (4 dp): {((m.seed_42 - m.paper_accuracy).abs() < 5e-5).sum()}")
    print("cells where every seed misses by > 0.02:")
    for _, r in m[g > 0.02].iterrows():
        print(f"  {r.model_key} {r.dataset} L{r.layer} {r.probe} {r.pooling}: paper {r.paper_accuracy:.4f}, "
              f"seeds {r.seed_min:.4f}-{r.seed_max:.4f}, best gap {r.best_seed_abs_gap:.4f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
