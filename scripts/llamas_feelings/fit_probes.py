"""Fit upstream LLM-SentimentProber probes on cached features.

Each job is one (dataset, layer, pooling, probe) cell. The probe is the
unchanged upstream `model_trainer.ModelTrainer` (Optuna TPE, 5 trials, seed 42,
80/20 split of the train set for model selection, refit on the full train set,
accuracy on the test set). The seed is 42 unless the job list has a `seed` column (seed sweep); a seeded
job writes upstream's files under <workdir>/seed_<s>/ so jobs with different seeds never share a file. The
seed reaches upstream's train/val split, Optuna's TPE sampler, every sklearn/boosting random_state and torch
initialisation. The wrapper adds two things only:

* `utils.set_seed(seed)` at the start of every job, so that torch-based probes
  (CNN, BiLSTM) are seeded per job instead of inheriting whatever state a
  worker process has (upstream seeds once in the parent process only);
* it records the Optuna study's best value (accuracy of the selected
  hyper-parameters on the 20 % validation split of the train set), which
  upstream computes but does not save. This is what validation-based
  layer/probe/pooling selection uses.

Jobs run in a fork-based process pool; features are loaded once in the parent
and shared copy-on-write. Results are appended to a CSV (one row per job), and
upstream's own per-cell CSV, predictions TSV and probe weights are written
under --workdir.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

FEATS: dict = {}
LABELS: dict = {}
ARGS = None


def _f32(a):
    import numpy as np
    a = np.asarray(a)
    if a.dtype == np.uint16:  # bf16 bit pattern
        return (a.astype(np.uint32) << 16).view(np.float32)
    return a.astype(np.float32)


def _layer(key, layer):
    a, layer_major, layers = FEATS[key]
    if layers is not None:  # layer-subset file (slice_layers.py)
        return a[layers.index(layer)]
    return a[layer] if layer_major else a[:, layer, :]


def concat_layer(ds: str, split: str, layer: int, pooling: str):
    import numpy as np
    if pooling == "concat-mean-max-min":
        return np.concatenate([_f32(_layer((ds, split, p), layer)) for p in ("mean", "max", "min")], axis=1)
    return _f32(_layer((ds, split, pooling), layer))


def run_job(job):
    ds, layer, pooling, probe_type, seed = job
    wd = ARGS.workdir if seed is None else os.path.join(ARGS.workdir, f"seed_{seed}")
    os.makedirs(wd, exist_ok=True)
    os.chdir(wd)
    seed = 42 if seed is None else seed
    import optuna
    import utils  # upstream
    import model_trainer as mt  # upstream

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    captured = {}
    orig = mt.optuna.create_study

    def create_study(*a, **k):
        s = orig(*a, **k)
        captured["study"] = s
        return s

    mt.optuna.create_study = create_study
    utils.set_seed(seed)
    t0 = time.time()
    xtr = concat_layer(ds, "train", layer, pooling)
    xte = concat_layer(ds, "test", layer, pooling)
    ytr, yte = LABELS[(ds, "train")], LABELS[(ds, "test")]
    multi = len(set(ytr)) > 2
    result_file = os.path.join("checkpoints", ARGS.model.replace("/", "_"), ds, f"layer_{layer}_{pooling}_{probe_type}.csv")
    trainer = mt.ModelTrainer(
        probe_type, hidden_states_train=xtr, labels_train=ytr, hidden_states_test=xte, labels_test=yte,
        n_trials=5, seed=seed, on_gpu=ARGS.on_gpu, dataset_name=ds, model_name=ARGS.model,
        pooling_method=pooling, result_file=result_file, multi_class=multi,
    )
    try:
        m = trainer.train_and_evaluate(layer)
        st = captured["study"]
        row = dict(dataset=ds, layer=layer, pooling=pooling, probe=probe_type, seed=seed,
                   test_accuracy=m["accuracy"], val_accuracy=st.best_value,
                   f1=m["f1_score"], mcc=m["mcc"], best_params=json.dumps(st.best_trial.params),
                   n_train=len(ytr), n_test=len(yte), dim=xtr.shape[1], seconds=round(time.time() - t0, 1), error="")
    except Exception as e:  # keep going; record failure
        row = dict(dataset=ds, layer=layer, pooling=pooling, probe=probe_type, seed=seed, test_accuracy="", val_accuracy="",
                   f1="", mcc="", best_params="", n_train=len(ytr), n_test=len(yte), dim=xtr.shape[1],
                   seconds=round(time.time() - t0, 1), error=repr(e)[:300])
    finally:
        mt.optuna.create_study = orig
    return row


FIELDS = ["model_key", "dataset", "layer", "pooling", "probe", "test_accuracy", "val_accuracy", "f1", "mcc",
          "best_params", "n_train", "n_test", "dim", "seconds", "error", "seed"]


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", required=True, help="upstream src dir (imports model_trainer, utils)")
    ap.add_argument("--workdir", required=True, help="where upstream writes checkpoints/, predictions/, weights/")
    ap.add_argument("--feats", required=True, help="dir with <ds>__<split>__<pooling>.safetensors")
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--jobs", required=True, help="CSV with dataset,layer,pooling,probe")
    ap.add_argument("--out", required=True, help="results CSV (appended; finished jobs skipped)")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--threads", type=int, default=1, help="BLAS threads per worker")
    ap.add_argument("--on-gpu", action="store_true")
    ARGS = ap.parse_args()
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = str(ARGS.threads)
    sys.path.insert(0, str(Path(ARGS.upstream).resolve()))
    Path(ARGS.workdir).mkdir(parents=True, exist_ok=True)

    import numpy as np
    import torch

    jobs = []
    with open(ARGS.jobs) as f:
        for r in csv.DictReader(f):
            jobs.append((r["dataset"], int(r["layer"]), r["pooling"], r["probe"],
                         int(r["seed"]) if r.get("seed") not in (None, "") else None))
    done = set()
    if os.path.exists(ARGS.out):
        with open(ARGS.out) as f:
            for r in csv.DictReader(f):
                if r["error"] == "":
                    s = r.get("seed")
                    s = None if s in (None, "") else int(s)
                    done.add((r["dataset"], int(r["layer"]), r["pooling"], r["probe"], s))
                    if s == 42:  # rows of an unseeded job list record seed 42
                        done.add((r["dataset"], int(r["layer"]), r["pooling"], r["probe"], None))
    jobs = [j for j in jobs if j not in done]
    # longest first: SVC/MLP/trees on concat
    cost = {"non-linear-svm": 6, "mlp": 5, "xgboost": 5, "random-forest": 4, "lightgbm": 4, "linear-svm": 2,
            "logistic-regression": 2, "knn": 1, "decision-tree": 2, "naive-bayes-gaussian": 1, "cnn": 1, "bilstm": 1}
    jobs.sort(key=lambda j: -(cost.get(j[3], 1) * (3 if j[2] == "concat-mean-max-min" else 1)))
    need = {(j[0], p) for j in jobs for p in (("mean", "max", "min") if j[2] == "concat-mean-max-min" else (j[2],))}
    for ds, p in sorted(need):
        for split in ("train", "test"):
            # memory-mapped; workers read only the layer slice they need
            side = json.load(open(os.path.join(ARGS.feats, f"{ds}__{split}__{p}.json")))
            lm = side["array"].get("axes") == "(layer, example, hidden)"
            FEATS[(ds, split, p)] = (np.load(os.path.join(ARGS.feats, f"{ds}__{split}__{p}.npy"), mmap_mode="r"), lm,
                                     side["array"].get("layers"))
            LABELS[(ds, split)] = np.load(os.path.join(ARGS.feats, f"{ds}__{split}__labels.npy")).tolist()
    print(f"{len(jobs)} jobs, {len(done)} already done, {ARGS.workers} workers", flush=True)
    torch.set_num_threads(ARGS.threads)

    new = not os.path.exists(ARGS.out)
    fields = FIELDS if new else next(csv.reader(open(ARGS.out)))  # keep an existing file's header (pre-seed CSVs)
    t0 = time.time()
    with open(ARGS.out, "a", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        ctx = mp.get_context("fork")
        with ctx.Pool(ARGS.workers, maxtasksperchild=20) as pool:
            for i, row in enumerate(pool.imap_unordered(run_job, jobs), 1):
                row["model_key"] = ARGS.model_key
                w.writerow(row)
                fo.flush()
                if i % 20 == 0 or row["error"]:
                    print(f"[{i}/{len(jobs)}] {time.time()-t0:.0f}s {row['dataset']} L{row['layer']} {row['pooling']} "
                          f"{row['probe']} acc={row['test_accuracy']} {row['error']}", flush=True)
    print(f"done {len(jobs)} jobs in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
