"""Cross-model extension of LLaMAs Have Feelings Too (diagnostic): Qwen3-8B, Gemma-3-4B-it, Gemma-3-12B-it,
compared with the three Llama models of the bf16 rerun.

Usage: analyze_extension.py <ext_dir> <llama_bf16_results_dir>
  ext dir   : <model-key>__{grid,f1}.csv and the job lists <model-key>__{grid,f1}_jobs.csv (the bucket's run/ folder)
  llama dir : <model-key>__grid.csv, <model-key>__f1.csv from the bf16 rerun (artifacts/llamas-bf16/keep/results;
              job lists in ../jobs)
Every job in a job list must have a clean result row (fit_probes.py records failures as error rows).

Writes into data/results/llamas-feelings/:
  extension_layer_profiles.csv  logistic regression, every fitted (model, dataset, layer, pooling): test and val accuracy
  extension_summary.csv         per model x dataset: validation-selected cell, test-selected (oracle) cell, best
                                early-layer cell (layer <= 5), last-token/mean-only selections (the pooling set every
                                model has), best last-token cell, bag-of-words baseline
  extension_figure1.csv         SST-2 last-token, six probes, per layer (Figure 1 analogue)
and figures/llamas-feelings/extension_depth_profiles.{png,pdf} (mean pooling, LR, test accuracy per layer).

Comparability caveats: upstream pools all 128 positions without the attention mask and keeps each tokenizer's
default padding side. Llama and Qwen pad on the right, so "last-token" is a pad/end token; Gemma pads on the left,
so it is the last real token. Mean pooling includes padding for every model. Relative depth is layer / (n_layers - 1)
over the probed indices hidden_states[0..n_layers-1]. Ties in validation accuracy go to the shallower layer.

Selections are within each model's own grid. The extension grids cover layers 0-8 and every 4th layer after
that with last-token, mean and attention pooling, plus concat at layers 0-5 and every 8th layer. The Llama grids
are the bf16 rerun's: 1B every layer and pooling; 3B/8B last-token and mean at {0,1,2,4,8,12,16,24} + Table 3
layers. Use the `*_ltmean` columns to compare models on the same pooling set.
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/results/llamas-feelings"
FIG = ROOT / "figures/llamas-feelings"
INV = {"reduced_imdb": "imdb", "reduced_emotion": "emotion", "sst2": "sst2", "rotten_tomatoes": "rotten_tomatoes"}
EXT = {"qwen3-8b": ("Qwen3-8B", 36), "gemma-3-4b-it": ("Gemma-3-4B-it", 34), "gemma-3-12b-it": ("Gemma-3-12B-it", 48)}
LLAMA = {"llama-3.2-1b-instruct": ("Llama-3.2-1B", 16), "llama-3.2-3b-instruct": ("Llama-3.2-3B", 28),
         "llama-3.1-8b-instruct": ("Llama-3.1-8B", 32)}
KEY = ["model_key", "dataset", "layer", "pooling", "probe"]


def load(d: Path, keys, name: str, joblist) -> pd.DataFrame:
    parts = []
    for k in keys:
        f = d / f"{k}__{name}.csv"
        x = pd.read_csv(f)
        x = x[x["error"].isna()]
        assert not x.duplicated(KEY).any(), f"duplicates in {f}"
        if True:  # restrict to the final job list (drops the bf16 rerun's pre-trim extras); require completeness
            jl = joblist(k, name)
            want = pd.read_csv(jl)[["dataset", "layer", "pooling", "probe"]].drop_duplicates()
            x = x.merge(want, on=["dataset", "layer", "pooling", "probe"], how="inner")
            assert len(x) == len(want), f"{f}: {len(want) - len(x)} jobs without a result"
        parts.append(x)
    x = pd.concat(parts, ignore_index=True)
    assert set(x["dataset"]) <= set(INV), "unmapped dataset"
    x["dataset"] = x["dataset"].map(INV)
    return x


def pick(g: pd.DataFrame, col: str):
    g = g.dropna(subset=[col]).sort_values(["layer", "pooling"])  # ties -> shallower layer, then pooling name
    return g.loc[g[col].idxmax()] if len(g) else None


def llama_jobs(jobs: Path):
    def f(k, name):
        jl = jobs / f"{k}__{name}_manual.csv"
        return jl if jl.exists() and len(pd.read_csv(jl)) else jobs / f"{k}__{name}.csv"
    return f


def main(ext_dir: Path, llama_dir: Path) -> None:
    ext_jobs = lambda k, name: ext_dir / f"{k}__{name}_jobs.csv"
    gx, fx = load(ext_dir, EXT, "grid", ext_jobs), load(ext_dir, EXT, "f1", ext_jobs)
    lj = llama_jobs(llama_dir.parent / "jobs")
    gl, fl = load(llama_dir, LLAMA, "grid", lj), load(llama_dir, LLAMA, "f1", lj)
    # Figure 1 analogue: logistic regression comes from the grid (same cell; an older f1 list also had it)
    fx = pd.concat([fx[fx.probe != "logistic-regression"],
                    gx[(gx.dataset == "sst2") & (gx.pooling == "last-token") & (gx.probe == "logistic-regression")]],
                   ignore_index=True)
    for name, x in (("ext grid", gx), ("ext f1", fx)):
        print(name, x.groupby("model_key").size().to_dict())
    grid = pd.concat([gx, gl], ignore_index=True)
    grid = grid[grid["probe"] == "logistic-regression"].copy()
    n_layers = {k: v[1] for k, v in {**EXT, **LLAMA}.items()}
    label = {k: v[0] for k, v in {**EXT, **LLAMA}.items()}
    grid["n_layers"] = grid["model_key"].map(n_layers)
    grid["rel_depth"] = grid["layer"] / (grid["n_layers"] - 1)
    grid["family"] = grid["model_key"].map(lambda k: "extension" if k in EXT else "llama (bf16 rerun)")
    grid[["family"] + KEY + ["n_layers", "rel_depth", "test_accuracy", "val_accuracy"]].sort_values(KEY).to_csv(
        OUT / "extension_layer_profiles.csv", index=False)

    bow = pd.read_csv(OUT / "bow_control.csv")
    bow["dataset"] = bow["dataset"].map(INV)
    assert bow["dataset"].notna().all()
    bow_best = bow.loc[bow.groupby("dataset")["val_accuracy"].idxmax()].set_index("dataset")
    rows = []
    for (mk, ds), g in grid.groupby(["model_key", "dataset"]):
        lm = g[g.pooling.isin(["last-token", "mean"])]
        v, o, e = pick(g, "val_accuracy"), pick(g, "test_accuracy"), pick(g[g.rel_depth <= 0.2], "val_accuracy")
        vl, ol, lt = pick(lm, "val_accuracy"), pick(lm, "test_accuracy"), pick(g[g.pooling == "last-token"], "val_accuracy")
        b = bow_best.loc[ds]
        rows.append(dict(
            family=g.family.iloc[0], model_key=mk, model=label[mk], dataset=ds, n_layers=n_layers[mk],
            cells=len(g), poolings=";".join(sorted(g.pooling.unique())),
            val_layer=v.layer, val_rel_depth=round(v.rel_depth, 3), val_pooling=v.pooling,
            val_test_accuracy=v.test_accuracy,
            oracle_layer=o.layer, oracle_pooling=o.pooling, oracle_test_accuracy=o.test_accuracy,
            early_val_layer=e.layer if e is not None else None, early_val_pooling=e.pooling if e is not None else None,
            early_val_test_accuracy=e.test_accuracy if e is not None else None,
            early_minus_val_selected=(e.test_accuracy - v.test_accuracy) if e is not None else None,
            early_definition="rel_depth <= 0.2, validation-selected",
            val_layer_ltmean=vl.layer, val_rel_depth_ltmean=round(vl.rel_depth, 3), val_pooling_ltmean=vl.pooling,
            val_test_accuracy_ltmean=vl.test_accuracy, oracle_test_accuracy_ltmean=ol.test_accuracy,
            best_last_token_layer=lt.layer, best_last_token_test_accuracy=lt.test_accuracy,
            bow_variant=b.variant, bow_test_accuracy=b.test_accuracy,
            val_selected_minus_bow=v.test_accuracy - b.test_accuracy,
        ))
    s = pd.DataFrame(rows).sort_values(["family", "model_key", "dataset"])
    s.to_csv(OUT / "extension_summary.csv", index=False)

    f1 = pd.concat([fx, fl], ignore_index=True)
    f1[KEY + ["test_accuracy", "val_accuracy"]].sort_values(KEY).to_csv(OUT / "extension_figure1.csv", index=False)

    pd.set_option("display.width", 250)
    print(s[["model", "dataset", "val_layer", "val_rel_depth", "val_pooling", "val_test_accuracy", "early_val_layer",
             "early_val_test_accuracy", "val_layer_ltmean", "val_test_accuracy_ltmean", "bow_test_accuracy"]]
          .round(4).to_string(index=False))
    figure(grid, label)


def figure(grid: pd.DataFrame, label: dict) -> None:
    import matplotlib.pyplot as plt

    sys.path.insert(0, str(ROOT / "scripts"))
    import figstyle as fs

    fs.use_style()
    P = fs.PALETTE
    color = {"llama-3.2-1b-instruct": P.clay_soft, "llama-3.2-3b-instruct": P.clay, "llama-3.1-8b-instruct": P.ember,
             "gemma-3-4b-it": P.teal, "gemma-3-12b-it": P.steel, "qwen3-8b": P.accent}
    # mean pooling only: a fixed pooling every grid has, with no per-layer selection; last-token means different
    # positions across tokenizers (right vs left padding), so it is not plotted across families
    g = grid[grid.pooling == "mean"]
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.6), sharex=True)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.86, bottom=0.36, wspace=0.28)
    names = {"sst2": "SST-2", "imdb": "IMDB", "rotten_tomatoes": "Rotten T.", "emotion": "Emotion"}
    for ax, ds in zip(axes, names):
        for mk in color:
            q = g[(g.model_key == mk) & (g.dataset == ds)].sort_values("rel_depth")
            if len(q):
                ax.plot(q.rel_depth, q.test_accuracy, lw=1.0, marker="o", ms=1.8, color=color[mk], label=label[mk],
                        ls="-" if mk in ("gemma-3-4b-it", "gemma-3-12b-it", "qwen3-8b") else "--")
        ax.set_title(names[ds], fontsize=9)
        ax.set_xlabel("Layer / number of layers")
        fs.clean_axes(ax, grid="y", spine="x", nbins=4)
    axes[0].set_ylabel("Test accuracy (LR, mean)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, frameon=False, fontsize=7)
    FIG.mkdir(parents=True, exist_ok=True)
    fs.finish(fig, FIG / "extension_depth_profiles")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
