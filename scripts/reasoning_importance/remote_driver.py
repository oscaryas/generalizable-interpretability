"""GPU driver for the reasoning-importance baseline (runs on the rented machine).

For each model (sequentially; the next model's weights are prefetched in a thread):
  for each dataset:
    1. run_probe_baseline.py extract  (released code path: right padding as loaded by transformers 5)
    2. DS models only: extract --skip-ctx --padding-side left  (labelled diagnostic)
    3. run_probe_baseline.py train on the primary configs (+ the diagnostic configs)
    4. hf buckets sync of the cache dirs (dry-run first, never --delete)
Progress goes to <work>/driver.log; per-cell CSVs to <work>/out/.

Usage: python -I remote_driver.py <work_dir> <run_dir> [model_name ...]
The HF token must already be in the environment (read from /proc/1/environ by the caller).
"""

import json
import os
import shutil
import subprocess
import sys
import threading
import time

from huggingface_hub import snapshot_download

WORK, RUN = sys.argv[1], sys.argv[2]
WRAP = os.path.join(WORK, "run_probe_baseline.py")
BUCKET = "hf://buckets/JinesisAutoInterp/generalizable-interpretability/reasoning-importance/baseline"
MODELS = {
    # name: (hf id, revision, key, datasets)
    "DeepSeek-R1-Distill-Qwen-7B": ("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "916b56a44061fd5cd7d6a8fb632557ed4f724f60",
                                    "deepseek-r1-distill-qwen-7b", ["math-500", "harp-standard"]),
    "Olmo-3-7B-Think": ("allenai/Olmo-3-7B-Think", "7c991fde2671813ab41745054310f60a610b0fac",
                        "olmo-3-7b-think", ["math-500", "harp-standard"]),
    "DeepSeek-R1-Distill-Qwen-1.5B": ("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562",
                                      "deepseek-r1-distill-qwen-1.5b", ["harp-standard"]),
    "DeepSeek-R1-Distill-Qwen-14B": ("deepseek-ai/DeepSeek-R1-Distill-Qwen-14B", "1df8507178afcc1bef68cd8c393f61a886323761",
                                     "deepseek-r1-distill-qwen-14b", ["math-500", "harp-standard"]),
    "gpt-oss-20b": ("openai/gpt-oss-20b", "ef533c924d202f1bffdd43e1f0593ad7d42484d6",
                    "gpt-oss-20b", ["math-500", "harp-standard"]),
}
PRIMARY = ["Context, All Layers, LW-MLP (h=128)", "Context, All Layers, Linear", "No Context, All Layers, LW-MLP (h=128)"]
DIAG = ["No Context, All Layers, LW-MLP (h=128)", "No Context, All Layers, Linear"]
order = sys.argv[3:] or list(MODELS)
LOG = open(os.path.join(WORK, "driver.log"), "a", buffering=1)
OUT = os.path.join(WORK, "out")
os.makedirs(OUT, exist_ok=True)


def log(msg):
    LOG.write(f"{time.strftime('%H:%M:%S')} {msg}\n")


def run(cmd, logfile):
    t0 = time.time()
    with open(logfile, "a") as fh:
        r = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT)
    log(f"  exit {r.returncode} in {time.time() - t0:.0f}s: {' '.join(cmd[3:6])} -> {os.path.basename(logfile)}")
    return r.returncode


paths = {}


def fetch(name):
    mid, rev, _, _ = MODELS[name]
    t0 = time.time()
    paths[name] = snapshot_download(mid, revision=rev, ignore_patterns=["original/*", "metal/*", "*.pth", "*.bin"])
    log(f"downloaded {name} in {time.time() - t0:.0f}s")


def push(local, remote):
    for extra in (["--dry-run"], []):
        r = subprocess.run(["hf", "buckets", "sync", local, remote] + extra, capture_output=True, text=True)
        log(f"  bucket sync {'dry-run ' if extra else ''}{remote.split('baseline/')[1]}: exit {r.returncode} "
            f"{(r.stdout + r.stderr).strip().splitlines()[-1][:200] if (r.stdout + r.stderr).strip() else ''}")
        if r.returncode:
            return False
    return True


th = threading.Thread(target=fetch, args=(order[0],))
th.start()
for i, name in enumerate(order):
    th.join()
    if i + 1 < len(order):
        th = threading.Thread(target=fetch, args=(order[i + 1],))
        th.start()
    mid, rev, key, datasets = MODELS[name]
    is_ds = "DeepSeek" in name
    for ds in datasets:
        log(f"== {name} {ds}")
        cache = os.path.join(WORK, "cache", key, "public", "cache", ds)
        lp = cache + "__noctx-leftpad"
        lg = os.path.join(WORK, "logs", f"{key}_{ds}.log")
        os.makedirs(os.path.dirname(lg), exist_ok=True)
        base = [sys.executable, "-I", WRAP]
        common = ["--run-dir", RUN, "--model-name", name, "--dataset", ds]
        if not os.path.exists(os.path.join(cache, "embeddings.json")):
            if run(base + ["extract"] + common + ["--model-path", paths[name], "--out", cache, "--device", "cuda"], lg):
                continue
        if is_ds and not os.path.exists(os.path.join(lp, "embeddings.json")):
            run(base + ["extract"] + common + ["--model-path", paths[name], "--out", lp, "--device", "cuda",
                                               "--skip-ctx", "--padding-side", "left"], lg)
        for src in [cache] + ([lp] if is_ds else []):
            meta = json.load(open(os.path.join(src, "embeddings.json")))
            meta.update(model_id=mid, revision=rev, source="public",
                        upstream_repo="https://github.com/technion-cs-nlp/reasoning-importance",
                        upstream_commit="ceeb7201b55858476a21e9e63e145ba2916ab159",
                        wrapper="scripts/reasoning_importance/run_probe_baseline.py (calls upstream functions per prompt)",
                        protocol="teacher-forced released greedy chains and released step labels (results.tar.gz)",
                        attention_implementation="transformers default", seed="n/a (deterministic forward)",
                        diagnostic=src.endswith("leftpad"))
            json.dump(meta, open(os.path.join(src, "embeddings.json"), "w"), indent=2)
        run(base + ["train"] + common + ["--emb", cache, "--out", os.path.join(OUT, f"baseline_seeds_{key}_{ds}.csv"),
                                         "--configs"] + PRIMARY, lg)
        if is_ds:
            run(base + ["train"] + common + ["--emb", lp, "--out",
                                             os.path.join(OUT, f"diagnostic_leftpad_noctx_seeds_{key}_{ds}.csv"),
                                             "--configs"] + DIAG, lg)
        push(cache, f"{BUCKET}/{key}/public/cache/{ds}")
        if is_ds:
            push(lp, f"{BUCKET}/{key}/public/cache/{ds}__noctx-leftpad")
    shutil.rmtree(paths[name].split("/snapshots/")[0], ignore_errors=True)
    log(f"removed weights {name}")
log("DRIVER DONE")
