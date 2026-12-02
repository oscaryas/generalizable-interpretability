"""Print the report's Markdown tables from data/results/llamas-feelings/*.csv."""

from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[2] / "data/results/llamas-feelings"
M = {"llama-3.2-1b-instruct": "1B", "llama-3.2-3b-instruct": "3B", "llama-3.1-8b-instruct": "8B"}
D = {"sst2": "SST-2", "imdb": "IMDB", "rotten_tomatoes": "Rotten T.", "emotion": "Emotion"}
P = {"logistic-regression": "LR", "linear-svm": "Lin. SVM", "non-linear-svm": "SVM (kernel)", "mlp": "MLP",
     "lightgbm": "LightGBM", "cnn": "CNN"}
Q = {"concat-mean-max-min": "concat", "last-token": "last-token", "attention": "attn", "mean": "mean", "max": "max"}


def f(x):
    return "n/a" if pd.isna(x) else f"{x:.4f}"


def d(x):
    return "n/a" if pd.isna(x) else f"{x:+.4f}"


t = pd.read_csv(R / "table3_replication.csv")
print("| Model | Dataset | # | Layer | Probe | Pooling | Paper | Replication | Δ | Val. acc. |")
print("| :--- | :--- | ---: | ---: | :--- | :--- | ---: | ---: | ---: | ---: |")
for _, r in t.iterrows():
    print(f"| {M[r.model_key]} | {D[r.dataset]} | {r.row} | {r.layer} | {P.get(r.probe, r.probe)} | {Q.get(r.pooling, r.pooling)} | "
          f"{f(r.paper_accuracy)} | {f(r.replication_accuracy)} | {d(r.delta)} | {f(r.replication_val_accuracy)} |")
ok = t.delta.notna()
print(f"\ncells with a result: {ok.sum()}/36; mean |Δ| {t.delta.abs().mean():.4f}; median |Δ| {t.delta.abs().median():.4f}; "
      f"max |Δ| {t.delta.abs().max():.4f}; |Δ|<=0.01: {(t.delta.abs() <= 0.01).sum()}")
w = t.loc[t.delta.abs().idxmax()]
print(f"worst: {M[w.model_key]} {D[w.dataset]} row {w.row} L{w.layer} {w.probe} {w.pooling} {w.delta:+.4f}")
for lo, hi, name in [(0, 5, "layer<=5"), (6, 99, "layer>=6")]:
    s = t[(t.layer >= lo) & (t.layer <= hi) & ok]
    print(f"{name}: n={len(s)} mean |Δ|={s.delta.abs().mean():.4f} within 0.01: {(s.delta.abs() <= 0.01).sum()}")

s = pd.read_csv(R / "table3_selection.csv")
print("\n| Model | Dataset | Paper top-1 (test-selected, 12 probes) | Ours, LR grid, test-selected | Ours, LR grid, validation-selected | Best last-token (val.-sel.) | TF-IDF LR | Unigram LR |")
print("| :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: |")
for _, r in s.iterrows():
    print(f"| {M[r.model_key]} | {D[r.dataset]} | {r.paper_top1:.4f} ({r.paper_top1_cell}) | {f(r.oracle_test)} ({r.get('oracle_cell', '')}) | "
          f"{f(r.valsel_test)} ({r.get('valsel_cell', '')}) | {f(r.valsel_last_token_test)} ({r.get('valsel_last_token_cell', '')}) | "
          f"{r.bow_tfidf:.4f} | {r.bow_count:.4f} |")
