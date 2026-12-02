"""Merge per-model probe result CSVs (fit_probes.py output) into data/results/llamas-feelings/probe_cells.csv."""

import os
import sys
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[2] / "data/results/llamas-feelings/probe_cells.csv"
KEY = ["model_key", "dataset", "layer", "pooling", "probe"]

frames = [pd.read_csv(f) for f in sys.argv[1:] if os.path.getsize(f) > 0]
d = pd.concat(frames, ignore_index=True)
d = d[d["error"].isna()].drop_duplicates(KEY, keep="last").sort_values(KEY)
d.to_csv(OUT, index=False)
print(len(d), "cells ->", OUT)
