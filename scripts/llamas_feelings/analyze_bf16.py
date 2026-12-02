"""Compare the bf16 rerun (authors' batch size 32, unmodified upstream pooling) with the paper and
the earlier T4 fp16 run. Writes into data/results/llamas-feelings/:

  table3_bf16_rerun.csv      36 Table 3 cells: paper, T4 fp16 run, bf16 rerun, deltas
  bf16_layer_profiles.csv    logistic-regression grid (layer x pooling x dataset), test and val accuracy
  bf16_early_layer_check.csv each failing Table 3 cell vs the same dataset/pooling across the grid
  bf16_selection.csv         best cell per model/dataset chosen on test (oracle) vs on validation
  bf16_figure1.csv           Figure 1 (SST-2, last-token, every layer, 6 probes)
Usage: analyze_bf16.py <results_dir> <jobs_dir>

Grid and Figure 1 rows are restricted to the final job lists (<key>__<set>_manual.csv when present and non-empty,
else <key>__<set>.csv): result CSVs also hold cells fitted before the 3B/8B grids were trimmed, and those
"extras" would make the grid irregular. They stay in the raw CSVs and are counted in the printed summary.
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/results/llamas-feelings"
INV = {"reduced_imdb": "imdb", "reduced_emotion": "emotion", "sst2": "sst2", "rotten_tomatoes": "rotten_tomatoes"}


KEY_RAW = ["dataset", "layer", "pooling", "probe"]


def load(results: Path, name: str, jobs: Path | None = None) -> pd.DataFrame:
    parts = []
    for f in sorted(results.glob(f"*__{name}.csv")):
        d = pd.read_csv(f)
        d = d[d["error"].isna()]
        assert not d.duplicated(["model_key"] + KEY_RAW).any(), f"duplicate cells in {f}"
        if jobs is not None:
            mk = f.name.split("__")[0]
            jl = jobs / f"{mk}__{name}_manual.csv"
            if not jl.exists() or len(pd.read_csv(jl)) == 0:
                jl = jobs / f"{mk}__{name}.csv"
            want = pd.read_csv(jl)[KEY_RAW].drop_duplicates()
            n0 = len(d)
            d = d.merge(want, on=KEY_RAW, how="inner")
            missing = len(want) - len(d)
            print(f"{f.name}: {len(d)} cells in final job list ({n0 - len(d)} pre-trim extras dropped, {missing} missing)")
            assert missing == 0, f"{f.name}: {missing} jobs of {jl.name} have no result; grid incomplete"
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    unmapped = set(d["dataset"]) - set(INV)
    assert not unmapped, f"unmapped datasets {unmapped}"
    d["dataset"] = d["dataset"].map(INV)
    return d


def argmax(g: pd.DataFrame, col: str) -> pd.Series:
    g = g.dropna(subset=[col])
    assert len(g), "empty group"
    return g.loc[g[col].idxmax()]


def main(results: Path) -> None:
    t3, grid, f1 = load(results, "t3"), load(results, "grid", JOBS), load(results, "f1", JOBS)
    key = ["model_key", "dataset", "layer", "probe", "pooling"]

    old = pd.read_csv(OUT / "table3_replication.csv")
    t = old.rename(columns={"replication_accuracy": "t4_fp16_accuracy", "replication_val_accuracy": "t4_fp16_val_accuracy",
                            "delta": "t4_fp16_delta"})
    t = t.merge(t3[key + ["test_accuracy", "val_accuracy", "best_params"]].rename(
        columns={"test_accuracy": "bf16_accuracy", "val_accuracy": "bf16_val_accuracy", "best_params": "bf16_best_params"}),
        on=key, how="left", validate="one_to_one")
    assert len(t) == 36 and t["bf16_accuracy"].notna().all(), "expected all 36 Table 3 cells"
    t["bf16_delta"] = t["bf16_accuracy"] - t["paper_accuracy"]
    t["bf16_minus_t4"] = t["bf16_accuracy"] - t["t4_fp16_accuracy"]
    cols = ["model_key", "dataset", "row", "layer", "probe", "pooling", "paper_accuracy", "t4_fp16_accuracy",
            "bf16_accuracy", "t4_fp16_delta", "bf16_delta", "bf16_minus_t4", "bf16_val_accuracy", "bf16_best_params"]
    t[cols].sort_values(["model_key", "dataset", "row"]).to_csv(OUT / "table3_bf16_rerun.csv", index=False)

    lr = grid[grid["probe"] == "logistic-regression"]
    lr[key + ["test_accuracy", "val_accuracy"]].sort_values(key).to_csv(OUT / "bf16_layer_profiles.csv", index=False)

    rows = []
    for _, r in t[t["bf16_delta"] < -0.02].iterrows():
        g = lr[(lr.model_key == r.model_key) & (lr.dataset == r.dataset) & (lr.pooling == r.pooling)]
        at = g[g.layer == r.layer]
        best = argmax(g, "test_accuracy") if len(g) else None
        near = g[(g.test_accuracy - r.paper_accuracy).abs() <= 0.005].layer.tolist()
        rows.append(dict(
            model_key=r.model_key, dataset=r.dataset, row=r["row"], layer=r.layer, probe=r.probe, pooling=r.pooling,
            paper_accuracy=r.paper_accuracy, bf16_accuracy=r.bf16_accuracy, bf16_delta=r.bf16_delta,
            grid_layers=len(g), grid_lr_at_paper_layer=at.test_accuracy.iloc[0] if len(at) else None,
            grid_best_layer=int(best.layer) if best is not None else None,
            grid_best_accuracy=best.test_accuracy if best is not None else None,
            grid_layers_within_0005_of_paper=";".join(map(str, near)),
            grid_coverage="none (pooling not in bf16 grid)" if not len(g) else "logistic regression only",
        ))
    pd.DataFrame(rows).to_csv(OUT / "bf16_early_layer_check.csv", index=False)

    sel = []
    for (mk, ds), g in lr.groupby(["model_key", "dataset"]):
        o, v = argmax(g, "test_accuracy"), argmax(g, "val_accuracy")
        sel.append(dict(model_key=mk, dataset=ds, cells=len(g), oracle_layer=o.layer, oracle_pooling=o.pooling,
                        oracle_test_accuracy=o.test_accuracy, val_layer=v.layer, val_pooling=v.pooling,
                        val_selected_test_accuracy=v.test_accuracy, oracle_minus_val=o.test_accuracy - v.test_accuracy))
    pd.DataFrame(sel).to_csv(OUT / "bf16_selection.csv", index=False)

    f1[key + ["test_accuracy", "val_accuracy"]].sort_values(key).to_csv(OUT / "bf16_figure1.csv", index=False)

    done = t["bf16_accuracy"].notna()
    d = t.loc[done, "bf16_delta"].abs()
    d4 = t.loc[done, "t4_fp16_delta"].abs()
    print(f"Table 3: {done.sum()}/36 cells | bf16 within 0.001: {(d <= 0.001).sum()}, within 0.01: {(d <= 0.01).sum()}, "
          f"mean |gap| {d.mean():.4f}, median {d.median():.4f} | T4: within 0.001 {(d4 <= 0.001).sum()}, "
          f"within 0.01 {(d4 <= 0.01).sum()}, mean {d4.mean():.4f}, median {d4.median():.4f}")
    diff = (t["bf16_accuracy"] - t["t4_fp16_accuracy"]).abs()
    print(f"bf16 vs T4 within 0.005: {(diff <= 0.005).sum()}/36; outside: "
          + "; ".join(f"{r.model_key} {r.dataset} L{r.layer} {r.probe} {r.pooling} {r.bf16_minus_t4:+.4f}"
                      for _, r in t[diff > 0.005].iterrows()))
    sel = pd.read_csv(OUT / "bf16_selection.csv")
    print(f"selection oracle-minus-val: max {sel.oracle_minus_val.max():.4f}, median {sel.oracle_minus_val.median():.4f}")


if __name__ == "__main__":
    JOBS = Path(sys.argv[2])
    main(Path(sys.argv[1]))
