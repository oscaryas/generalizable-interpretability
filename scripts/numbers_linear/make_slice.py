"""Take a small, stratified slice of NumProbe's raw.jsonl for the CPU smoke test.

Keeps the first N train / M val / M test rows of every digit count (2-10), in file order,
so the slice is deterministic and uses the authors' own split labels unchanged.

Usage: python make_slice.py <raw.jsonl> <out.jsonl> [n_train] [n_eval]
"""
import json
import sys
from collections import Counter

src, dst = sys.argv[1], sys.argv[2]
n_train = int(sys.argv[3]) if len(sys.argv) > 3 else 40
n_eval = int(sys.argv[4]) if len(sys.argv) > 4 else 10
quota = {"train": n_train, "val": n_eval, "test": n_eval}

seen = Counter()
kept = []
with open(src, encoding="utf-8") as fh:
    for line in fh:
        js = json.loads(line)
        key = (js["num_digits"], js["split"])
        if seen[key] < quota[js["split"]]:
            seen[key] += 1
            kept.append(line)

with open(dst, "w", encoding="utf-8") as fh:
    fh.writelines(kept)
print(f"kept {len(kept)} rows:", dict(Counter(json.loads(l)["split"] for l in kept)))
