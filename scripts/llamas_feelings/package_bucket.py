"""Package one model's extraction cache and fitted probes into the bucket layout (spec section 2.7).

<out>/cache/<dataset>__<split>__<pooling>/layer_XX.npy + layer_XX.json, index.npz + index.json
<out>/probes/<dataset>/layer_XX__<pooling>__<probe>.pth + .json

Inputs:
  --feats    extract_features.py output dir: <ds>__<split>__<pooling>.npy (examples, layers, hidden) + .json,
             <ds>__<split>__labels.npy
  --workdir  fit_probes.py --workdir (upstream writes weights/<model>/<ds>/*.joblib and models/<model>/<ds>/*.pt)
  --results  fit_probes.py result CSVs (metrics and best_params for the probe sidecars)

Probe .pth formats:
  linear (logistic-regression, linear-svm): nn.Linear(dim, n_out) state dict (weight = coef_, bias = intercept_);
  torch probes (bilstm, cnn): upstream's state dict unchanged;
  other sklearn/xgboost/lightgbm probes: torch.save({"model": estimator}); load with weights_only=False.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import joblib
import numpy as np
import torch


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--results", nargs="*", default=[])
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--poolings", nargs="+", default=["last-token", "mean"])
    ap.add_argument("--git-commit", default="")
    ap.add_argument("--seed", type=int, default=42, help="fit seed recorded in the probe sidecars")
    ap.add_argument("--parts", nargs="+", default=["cache", "probes"], choices=["cache", "probes"])
    args = ap.parse_args()
    feats, out = Path(args.feats), Path(args.out)

    # ---- activation cache, one file per layer
    n_cache = 0
    for side_path in sorted(feats.glob("*__*__*.json")) if "cache" in args.parts else []:
        ds, split, pooling = side_path.stem.split("__")
        if pooling not in args.poolings:
            continue
        side = json.loads(side_path.read_text())
        arr = np.load(feats / f"{ds}__{split}__{pooling}.npy", mmap_mode="r")
        assert side["array"].get("axes", "(example, layer, hidden)") != "(layer, example, hidden)"
        d = out / "cache" / f"{ds}__{split}__{pooling}"
        d.mkdir(parents=True, exist_ok=True)
        labels = np.load(feats / f"{ds}__{split}__labels.npy")
        np.savez(d / "index.npz", labels=labels, row=np.arange(len(labels)))
        base = {k: v for k, v in side.items() if k != "array"}
        base.update(
            dataset=ds,
            split=split,
            pooling=pooling,
            example_count=int(arr.shape[0]),
            parent_file=f"{ds}__{split}__{pooling}.npy",
            parent_shape=list(arr.shape),
            parent_dtype=side["array"].get("dtype"),
        )
        (d / "index.json").write_text(
            json.dumps(dict(base, file="index.npz", contents="labels and row order shared by every layer file",
                            sha256=sha256(d / "index.npz")), indent=1)
        )
        bf16 = arr.dtype == np.uint16
        for layer in range(arr.shape[1]):
            p = d / f"layer_{layer:02d}.npy"
            np.save(p, np.ascontiguousarray(arr[:, layer, :]))
            (d / f"layer_{layer:02d}.json").write_text(
                json.dumps(
                    dict(
                        base,
                        file=p.name,
                        layer=layer,
                        layer_convention="upstream hidden_states[layer], layer 0 = embedding output",
                        shape=[int(arr.shape[0]), int(arr.shape[2])],
                        dtype=("bfloat16 bit pattern stored as uint16; decode: "
                               "torch.from_numpy(np.load(f).astype(np.int16)).view(torch.bfloat16)"
                               if bf16 else str(arr.dtype)),
                        sha256=sha256(p),
                        size_bytes=p.stat().st_size,
                    ),
                    indent=1,
                )
            )
            n_cache += 1
    print(f"cache: {n_cache} layer files", flush=True)

    # ---- probes
    if "probes" not in args.parts:
        return
    rows = {}
    for rp in args.results:
        set_name = Path(rp).stem.split("__")[-1]
        if not Path(rp).exists():
            continue
        for r in csv.DictReader(open(rp)):
            if r["error"]:
                continue
            key = (r["dataset"], int(r["layer"]), r["pooling"], r["probe"])
            rows.setdefault(key, dict(r, probe_sets=[]))["probe_sets"].append(set_name)
    mdir = args.model.replace("/", "_")
    wd = Path(args.workdir)
    probes ={"bilstm", "cnn", "decision-tree", "knn", "lightgbm", "linear-svm", "logistic-regression", "mlp",
              "naive-bayes-gaussian", "non-linear-svm", "random-forest", "xgboost", "trainable-pooling"}
    n_probe = 0
    for f in sorted(list((wd / "weights" / mdir).glob("*/*.joblib")) + list((wd / "models" / mdir).glob("*/*.pt"))):
        ds = f.parent.name
        # "layer_<L>_<pooling>_<probe>_best.<ext>"; pooling and probe may contain '-'
        m = re.match(r"layer_(\d+)_(.+)_best\.(joblib|pt)$", f.name)
        layer, rest = int(m.group(1)), m.group(2)
        probe = next(p for p in sorted(probes, key=len, reverse=True) if rest.endswith("_" + p))
        pooling = rest[: -len(probe) - 1]
        if (ds, layer, pooling, probe) not in rows:
            continue  # weights written but the job's result row is not in yet; picked up next pass
        d = out / "probes" / ds
        d.mkdir(parents=True, exist_ok=True)
        name = f"layer_{layer:02d}__{pooling}__{probe}"
        p = d / f"{name}.pth"
        if p.exists() and (d / f"{name}.json").exists() and p.stat().st_mtime >= f.stat().st_mtime:
            continue  # already packaged in an earlier incremental pass
        if f.suffix == ".pt":
            sd = torch.load(f, map_location="cpu", weights_only=True)
            torch.save(sd, p)
            fmt = f"torch state dict of upstream model_trainer {'BiLSTM' if probe == 'bilstm' else 'CNNClassifier' if probe == 'cnn' else probe}"
        else:
            est = joblib.load(f)
            if probe in ("logistic-regression", "linear-svm"):
                w = np.asarray(est.coef_, dtype=np.float32)
                b = np.asarray(est.intercept_, dtype=np.float32)
                torch.save({"weight": torch.from_numpy(w), "bias": torch.from_numpy(b)}, p)
                fmt = (f"nn.Linear({w.shape[1]}, {w.shape[0]}) state dict; classes {est.classes_.tolist()}; "
                       "binary: logit for classes[1] = x @ weight.T + bias")
            else:
                torch.save({"model": est}, p)
                fmt = f"fitted {type(est).__name__} pickled inside the .pth; torch.load(f, weights_only=False)['model']"
        r = rows.get((ds, layer, pooling, probe), {})
        (d / f"{name}.json").write_text(
            json.dumps(
                dict(
                    model_id=args.model,
                    model_key=args.model_key,
                    source="public",
                    dataset=ds,
                    layer=layer,
                    pooling=pooling,
                    probe=probe,
                    format=fmt,
                    input_cache=(f"cache/{ds}__train__{pooling}/layer_{layer:02d}.npy"
                                 if pooling in args.poolings else
                                 f"not uploaded ({pooling} pooling; only {args.poolings} caches are stored)"),
                    fit=(f"upstream model_trainer.ModelTrainer.train_and_evaluate: Optuna TPE seed {args.seed}, 5 trials, "
                         f"80/20 split of train (random_state {args.seed}) for selection, refit on full train"),
                    best_params=json.loads(r["best_params"]) if r.get("best_params") else None,
                    val_accuracy=float(r["val_accuracy"]) if r.get("val_accuracy") else None,
                    test_accuracy=float(r["test_accuracy"]) if r.get("test_accuracy") else None,
                    f1=float(r["f1"]) if r.get("f1") else None,
                    mcc=float(r["mcc"]) if r.get("mcc") else None,
                    probe_sets=r.get("probe_sets"),
                    seed=args.seed,
                    upstream_file=str(f.relative_to(wd)),
                    upstream_sha256=sha256(f),
                    wrapper_git_commit=args.git_commit or None,
                    sha256=sha256(p),
                ),
                indent=1,
            )
        )
        n_probe += 1
    print(f"probes: {n_probe}", flush=True)


if __name__ == "__main__":
    main()
