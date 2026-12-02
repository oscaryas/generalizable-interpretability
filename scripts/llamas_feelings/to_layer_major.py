"""Rewrite cached feature arrays from (example, layer, hidden) to (layer, example, hidden).

Values are copied unchanged; only the axis order changes, so that one layer is
one contiguous block on disk. The sidecar is updated with the new axes/shape,
the new SHA-256, and the SHA-256 of the extraction-time file.
Usage: to_layer_major.py <dir> [<dir> ...]   (skips files already layer-major)
"""

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


def convert(npy: Path) -> None:
    side_p = npy.with_suffix(".json")
    side = json.loads(side_p.read_text())
    if side["array"].get("axes") == "(layer, example, hidden)":
        return
    src = np.load(npy, mmap_mode="r")
    n, L, d = src.shape
    tmp = npy.with_name(npy.name + ".lm.part")
    dst = np.lib.format.open_memmap(tmp, mode="w+", dtype=src.dtype, shape=(L, n, d))
    step = max(1, (1 << 28) // (L * d * src.dtype.itemsize))  # ~256 MB of rows at a time
    for i in range(0, n, step):
        dst[:, i:i + step, :] = np.swapaxes(np.asarray(src[i:i + step]), 0, 1)
    dst.flush()
    del dst, src
    side.setdefault("sha256_extracted_layout", side.get("sha256"))
    os.replace(tmp, npy)
    side["array"]["axes"] = "(layer, example, hidden)"
    side["array"]["shape"] = [L, n, d]
    side["array"]["note"] = "transposed from extraction layout (example, layer, hidden) by scripts/llamas_feelings/to_layer_major.py; values unchanged"
    side["sha256"] = sha256(npy)
    side_p.write_text(json.dumps(side, indent=2))
    print("converted", npy.name, flush=True)


if __name__ == "__main__":
    for d in sys.argv[1:]:
        for npy in sorted(Path(d).glob("*.npy")):
            if npy.name.endswith("__labels.npy") or not npy.with_suffix(".json").exists():
                continue
            convert(npy)
