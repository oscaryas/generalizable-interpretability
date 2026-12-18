"""Load every raw dataset through upstream's loader once (run via erp_compat.py in the
baseline env with ERP_DATASET_CACHE set) so that the cache is populated and row counts logged."""
import json
import sys
import time

from data_utils import DatasetManager

NAMES = sys.argv[1:]
counts = {}
for name in NAMES:
    for attempt in range(6):
        try:
            ds = DatasetManager._load_raw_datasets_and_transform(name)
            break
        except Exception as e:  # transient Hub errors (connection resets, 429s)
            print(f"{name}: attempt {attempt} failed: {type(e).__name__}: {e}"[:400], flush=True)
            time.sleep(20 * (attempt + 1))
    else:
        raise SystemExit(f"{name}: giving up")
    counts[name] = len(ds)
    print(f"{name}: {len(ds)} rows", flush=True)
print(json.dumps(counts))
