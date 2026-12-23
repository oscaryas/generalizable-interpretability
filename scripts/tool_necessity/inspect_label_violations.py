"""Inspect records whose split cluster disagrees with metadata.correct_count.

Usage: python3 scripts/tool_necessity/inspect_label_violations.py Qwen3-8B truthfulqa
"""

import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
model, ds = sys.argv[1], sys.argv[2]
base = ROOT / "external" / "tool-necessity" / "raw_data" / ds / model
all_md = {}
for f in ("necessary_all", "unnecessary_all"):
    for r in json.load(open(base / f"{f}.json")):
        all_md[r["id"]] = (f, r["metadata"])
for c in ["necessary_called", "necessary_Notcalled", "unnecessary_called", "unnecessary_Notcalled"]:
    recs = json.load(open(base / f"{c}.json"))
    cc = collections.Counter(r["metadata"]["correct_count"] for r in recs)
    src = collections.Counter(all_md[r["id"]][0] for r in recs)
    cc_all = collections.Counter(all_md[r["id"]][1]["correct_count"] for r in recs)
    same = sum(all_md[r["id"]][1]["correct_count"] == r["metadata"]["correct_count"] for r in recs)
    print(c, "split correct_count:", dict(sorted(cc.items())))
    print("   *_all source:", dict(src), "| *_all correct_count:", dict(sorted(cc_all.items())), "| same:", same, "/", len(recs))
    print("   metadata keys:", sorted(recs[0]["metadata"]))
