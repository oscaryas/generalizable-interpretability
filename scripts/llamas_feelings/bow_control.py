"""Bag-of-words control for the LLaMAs Have Feelings Too replication.

TF-IDF (word uni+bigrams) + logistic regression on the same train/test CSVs
the upstream code reads. Model selection mirrors the upstream probe protocol:
Optuna TPE (seed 42), 5 trials over C in [1e-4, 1e2] (log), scored on a
20 % split of the train set (train_test_split random_state=42); refit on the
full train set; accuracy on the test set. A unigram count-vector variant is
reported as well. No LLM is involved.
"""

from __future__ import annotations

import argparse
import csv
import os
import time

import numpy as np
import optuna
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

DATASETS = ["sst2", "reduced_imdb", "rotten_tomatoes", "reduced_emotion"]
VARIANTS = {
    "tfidf-1-2gram-lr": lambda: TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
    "count-unigram-lr": lambda: CountVectorizer(ngram_range=(1, 1), min_df=1, binary=True),
}


def run(ds_dir: str, ds: str, variant: str) -> dict:
    tr = pd.read_csv(os.path.join(ds_dir, f"{ds}_train.csv"))
    te = pd.read_csv(os.path.join(ds_dir, f"{ds}_test.csv"))
    xtr, ytr = tr["text"].astype(str).tolist(), tr["label"].to_numpy()
    xte, yte = te["text"].astype(str).tolist(), te["label"].to_numpy()
    a_tr, a_val, y_a, y_val = train_test_split(xtr, ytr, test_size=0.2, random_state=42)

    def fit(texts, labels, C):
        vec = VARIANTS[variant]()
        X = vec.fit_transform(texts)
        clf = LogisticRegression(C=C, max_iter=1000, random_state=42, solver="lbfgs")
        clf.fit(X, labels)
        return vec, clf

    def objective(trial):
        C = trial.suggest_float("C", 1e-4, 1e2, log=True)
        vec, clf = fit(a_tr, y_a, C)
        return accuracy_score(y_val, clf.predict(vec.transform(a_val)))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=5)
    vec, clf = fit(xtr, ytr, study.best_params["C"])
    acc = accuracy_score(yte, clf.predict(vec.transform(xte)))
    return dict(dataset=ds, variant=variant, test_accuracy=round(acc, 4), val_accuracy=round(study.best_value, 4),
                C=study.best_params["C"], n_train=len(ytr), n_test=len(yte), vocab=len(vec.vocabulary_))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    for ds in DATASETS:
        for v in VARIANTS:
            t = time.time()
            r = run(a.datasets_dir, ds, v)
            r["seconds"] = round(time.time() - t, 1)
            print(r, flush=True)
            rows.append(r)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
