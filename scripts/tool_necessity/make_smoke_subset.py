"""Write a tiny 4-cluster subset of the released raw_data for the CPU smoke test.

Usage: python3 scripts/tool_necessity/make_smoke_subset.py <work_dir> [n_per_cluster]
Copies the first n records of each cluster of raw_data/truthfulqa/Qwen3-8B into
<work_dir>/raw_data/smoke/. The prompts are the Qwen3-8B probing inputs; the labels are
Qwen3-8B's, so a probe trained on another model's features only tests that the pipeline runs.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "external" / "tool-necessity" / "raw_data" / "truthfulqa" / "Qwen3-8B"
work, n = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 8
out = work / "raw_data" / "smoke"
out.mkdir(parents=True, exist_ok=True)
for c in ["necessary_called", "necessary_Notcalled", "unnecessary_called", "unnecessary_Notcalled"]:
    recs = json.load(open(SRC / f"{c}.json"))[:n]
    json.dump(recs, open(out / f"{c}.json", "w"), indent=1)
    print(c, len(recs))
