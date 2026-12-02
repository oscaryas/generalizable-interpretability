"""Write layer-subset, layer-major copies of cached feature arrays.

Used for the 8B max/min/attention caches, whose full size did not fit the
local disk budget: only the layers that some fitted cell needs are kept.
Values are copied unchanged. Sidecar gains array.layers (original layer index
of each stored slice) and the SHA-256 of the full extraction-time file.
Usage: slice_layers.py <src_dir> <dst_dir> <layers comma-separated> <pooling> [<pooling> ...]
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


src, dst = Path(sys.argv[1]), Path(sys.argv[2])
layers = [int(x) for x in sys.argv[3].split(",")]
pools = sys.argv[4:]
dst.mkdir(parents=True, exist_ok=True)
for npy in sorted(src.glob("*.npy")):
    parts = npy.stem.split("__")
    if len(parts) != 3 or parts[2] not in pools:
        continue
    side = json.loads(npy.with_suffix(".json").read_text())
    a = np.load(npy, mmap_mode="r")  # (N, L, D) extraction layout
    n, L, d = a.shape
    out = dst / npy.name
    o = np.lib.format.open_memmap(out, mode="w+", dtype=a.dtype, shape=(len(layers), n, d))
    step = 512
    for i in range(0, n, step):
        o[:, i:i + step, :] = np.swapaxes(np.asarray(a[i:i + step][:, layers, :]), 0, 1)
    o.flush()
    del o
    side["sha256_extracted_layout"] = side.get("sha256")
    side["array"]["axes"] = "(layer, example, hidden)"
    side["array"]["shape"] = [len(layers), n, d]
    side["array"]["layers"] = layers
    side["array"]["note"] = f"layer subset {layers} of {L}, transposed by scripts/llamas_feelings/slice_layers.py; values unchanged"
    side["sha256"] = sha256(out)
    out.with_suffix(".json").write_text(json.dumps(side, indent=2))
    print("sliced", npy.name, flush=True)
print("SLICE_DONE", flush=True)
