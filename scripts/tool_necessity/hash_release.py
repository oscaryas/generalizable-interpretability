"""SHA-256 of the released data files, an aggregate hash of the probe weights, and a comparison
with the Hugging Face dataset mirror (yizecheng/model-adaptive-tool-necessity).

Writes data/results/tool-necessity/release_sha256.csv.
Usage: python3 scripts/tool_necessity/hash_release.py
"""

import csv
import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / "external" / "tool-necessity"
OUT = ROOT / "data" / "results" / "tool-necessity" / "release_sha256.csv"
HF = "yizecheng/model-adaptive-tool-necessity"
HF_REV = "cc92815d77444dee391bdd2709d2935c72ffdfb6"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def hf_tree(path):
    url = f"https://huggingface.co/api/datasets/{HF}/tree/{HF_REV}/{path}"
    return json.load(urllib.request.urlopen(url))


def git_blob(p):
    data = p.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


rows = []
hf = {}
for d in sorted({p.parent for p in (REPO / "raw_data").rglob("*.json")}):
    rel = d.relative_to(REPO).as_posix()
    try:
        for e in hf_tree(rel):
            if e["type"] == "file":
                hf[e["path"]] = e
    except Exception as exc:  # noqa: BLE001
        print("HF tree failed for", rel, exc)
for p in sorted((REPO / "raw_data").rglob("*.json")):
    rel = p.relative_to(REPO).as_posix()
    h = sha(p)
    e = hf.get(rel)
    if e is None:
        status = "absent"
    elif e.get("lfs"):
        status = "match (lfs sha256)" if e["lfs"]["oid"] == h else "differs"
    else:
        status = "match (git blob)" if e["oid"] == git_blob(p) else "differs"
    rows.append(dict(file=rel, bytes=p.stat().st_size, sha256=h, hf_mirror=status))
for kind in ("necessity", "action"):
    files = sorted((REPO / f"probe_weights_{kind}").rglob("*.npz"))
    agg = hashlib.sha256("".join(f"{f.relative_to(REPO).as_posix()}:{sha(f)}\n" for f in files).encode()).hexdigest()
    rows.append(dict(file=f"probe_weights_{kind}/ ({len(files)} .npz, aggregate of 'path:sha256' lines)",
                     bytes=sum(f.stat().st_size for f in files), sha256=agg, hf_mirror="not mirrored"))
OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
from collections import Counter  # noqa: E402
print(Counter(r["hf_mirror"] for r in rows))
print("wrote", OUT)
