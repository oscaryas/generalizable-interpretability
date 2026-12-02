#!/usr/bin/env bash
# LLaMAs Have Feelings Too: cross-model extension (diagnostic; the baseline is only partly recovered).
# Authors' code at the pinned commit, same protocol as the bf16 rerun (bf16 on an A100, batch 32, unmodified
# upstream pooling call, raw text, max_length 128, tokenizer defaults, seed 42). Gemma-3 4B/12B load as
# Gemma3ForConditionalGeneration; extract_features.py aliases text_config.num_hidden_layers/hidden_size onto
# the top-level config so upstream's get_total_layers works (recorded as compat_shim in every sidecar).
#
# Job design per model (a reduced version of the paper's search, budget-limited):
#   grid   : logistic regression, 4 datasets x {last-token, mean, attention} x layers 0..8 + every 4th layer
#            after 8, and concat-mean-max-min at layers 0..5 + every 8th layer
#   f1     : Figure 1 analogue, SST-2 last-token, the six cheaper probes, same layers as the grid (its logistic
#            regression comes from the grid)
#
#   bash scripts/llamas_feelings/run_extension.sh setup <model-key>
#   bash scripts/llamas_feelings/run_extension.sh smoke <model-key>
#   bash scripts/llamas_feelings/run_extension.sh all <model-key>
# Bucket: llamas-feelings/extensions/<model-key>/public/{cache,probes,run}
set -euo pipefail

ROOT=$(pwd)
UP=$ROOT/external/llm-sentimentprober/src
RUN=$ROOT/artifacts/llamas-ext
VENV=$RUN/venv
BUCKET=hf://buckets/JinesisAutoInterp/generalizable-interpretability/llamas-feelings/extensions
WORKERS=${WORKERS:-28}
mkdir -p "$RUN/logs" "$RUN/jobs" "$RUN/results"

if [ -z "${HF_TOKEN:-}" ]; then
  HF_TOKEN=$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^HF_TOKEN=//p'); export HF_TOKEN
fi
[ -n "$HF_TOKEN" ] || { echo "HF_TOKEN missing"; exit 1; }
export MPLBACKEND=Agg HF_HUB_ENABLE_HF_TRANSFER=1 TOKENIZERS_PARALLELISM=false PATH="$HOME/.local/bin:$PATH"

declare -A ID REV
ID[qwen3-8b]=Qwen/Qwen3-8B;                  REV[qwen3-8b]=b968826d9c46dd6066d109eabc6255188de91218
ID[gemma-3-4b-it]=google/gemma-3-4b-it;      REV[gemma-3-4b-it]=093f9f388b31de276ce2de164bdc2081324b9767
ID[gemma-3-12b-it]=google/gemma-3-12b-it;    REV[gemma-3-12b-it]=96b6f1eccf38110c56df3a15bffe176da04bfd80

KEY=${2:-}
[ -n "$KEY" ] && [ -n "${ID[$KEY]:-}" ] || { echo "usage: $0 setup|smoke|all <model-key: ${!ID[*]}>"; exit 2; }

setup() {
  command -v uv >/dev/null || pip install -q uv
  [ -x "$VENV/bin/python" ] || uv venv -q -p 3.12 "$VENV"
  # the bf16 rerun's pinned versions (transformers 4.51.3 supports Qwen3 and Gemma-3)
  uv pip install -q -p "$VENV/bin/python" --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0
  uv pip install -q -p "$VENV/bin/python" transformers==4.51.3 datasets==3.5.0 scikit-learn==1.6.1 numpy==2.2.5 \
    pandas==2.2.3 matplotlib==3.10.1 optuna==4.3.0 seaborn==0.13.2 xgboost==3.0.0 lightgbm==4.6.0 \
    accelerate==1.6.0 nltk==3.9.1 evaluate==0.4.3 sentencepiece==0.2.0 protobuf==5.29.4 tiktoken==0.9.0 \
    safetensors==0.5.3 huggingface_hub==0.30.2 hf_transfer joblib
  uv tool install -q "huggingface_hub[hf_xet]>=1.20" --force >/dev/null
  local dir="$UP/models/${ID[$KEY]//\//_}"
  # always resolve the pinned revision (idempotent; a stale directory from another revision is overwritten)
  "$VENV/bin/python" -c "
from huggingface_hub import snapshot_download
snapshot_download('${ID[$KEY]}', revision='${REV[$KEY]}', local_dir='$dir', ignore_patterns=['original/*'])"
  "$VENV/bin/python" - <<'E'
import torch, transformers
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0),
      "cc", torch.cuda.get_device_capability(0), "transformers", transformers.__version__)
E
}

extract() {
  "$VENV/bin/python" scripts/llamas_feelings/extract_features.py --upstream "$UP" --model "${ID[$KEY]}" \
    --model-key "$KEY" --revision "${REV[$KEY]}" --batch-size 32 --out "$RUN/feats/$KEY" "$@"
}

verify() {
  "$VENV/bin/python" scripts/llamas_feelings/verify_extract.py --upstream "$UP" --model "${ID[$KEY]}" \
    --feats "$RUN/feats/$KEY" --dataset sst2 --split test --n 64 --layers 0 3 5 12 \
    --out "$RUN/feats/$KEY/verify_extract_sst2_test.json"
}

make_jobs() {  # layer count from the extraction sidecar
  "$VENV/bin/python" - "$RUN/feats/$KEY" "$RUN/jobs" "$KEY" <<'E'
import csv, glob, json, sys
feats, out, key = sys.argv[1:]
side = json.load(open(sorted(glob.glob(f"{feats}/sst2__test__mean.json"))[0]))
n = side["array"]["shape"][1]
layers = sorted(set(range(min(9, n))) | set(range(12, n, 4)))
concat_layers = sorted(set(range(min(6, n))) | set(range(8, n, 8)))
ds = ["sst2", "reduced_imdb", "rotten_tomatoes", "reduced_emotion"]
grid = [(d, l, p, "logistic-regression") for d in ds for l in layers for p in ("last-token", "mean", "attention")]
grid += [(d, l, "concat-mean-max-min", "logistic-regression") for d in ds for l in concat_layers]
# logistic regression for the Figure 1 analogue comes from the grid (same cell); listing it twice would make the
# two concurrent fit processes write the same upstream weight/prediction files
f1 = [("sst2", l, "last-token", p) for l in layers for p in
      ("bilstm", "decision-tree", "knn", "linear-svm", "naive-bayes-gaussian")]
for name, rows in (("grid", grid), ("f1", f1)):
    with open(f"{out}/{key}__{name}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["dataset", "layer", "pooling", "probe"]); w.writerows(sorted(set(rows)))
    print(key, name, len(set(rows)), "jobs; layers", layers if name == "f1" else (layers, concat_layers))
E
}

fit() {  # $1 = job set
  "$VENV/bin/python" scripts/llamas_feelings/fit_probes.py --upstream "$UP" --workdir "$RUN/work/$KEY" \
    --feats "$RUN/feats/$KEY" --model "${ID[$KEY]}" --model-key "$KEY" --jobs "$RUN/jobs/${KEY}__$1.csv" \
    --out "$RUN/results/${KEY}__$1.csv" --workers "$WORKERS"
}

package_upload() {  # $@ = parts (cache probes); additive sync, never --delete
  local out="$RUN/bucket/$KEY/public"
  "$VENV/bin/python" scripts/llamas_feelings/package_bucket.py --feats "$RUN/feats/$KEY" \
    --workdir "$RUN/work/$KEY" --results "$RUN"/results/"${KEY}"__*.csv --model "${ID[$KEY]}" --model-key "$KEY" \
    --out "$out" --parts "$@"
  mkdir -p "$out/run"
  for f in "$RUN"/results/"${KEY}"__*.csv; do [ -e "$f" ] && cp -f "$f" "$out/run/"; done
  for f in "$RUN"/jobs/"${KEY}"__*.csv; do [ -e "$f" ] && cp -f "$f" "$out/run/$(basename "${f%.csv}")_jobs.csv"; done
  cp -f "$RUN/feats/$KEY"/verify_extract_*.json "$RUN"/logs/*"$KEY"*.log "$out/run/" 2>/dev/null || true
  hf buckets sync "$out" "$BUCKET/$KEY/public"
  hf buckets ls "${BUCKET#hf://buckets/}/$KEY/public" -R | awk '{print $1, $NF}' \
    | sed "s#llamas-feelings/extensions/$KEY/public/##" | sort -k2 > "$RUN/logs/${KEY}_remote_sizes.txt"
  (cd "$out" && find . -type f -printf '%s %P\n' | sort -k2) > "$RUN/logs/${KEY}_local_sizes.txt"
  diff "$RUN/logs/${KEY}_local_sizes.txt" "$RUN/logs/${KEY}_remote_sizes.txt" \
    && echo "$KEY: upload verified ($(wc -l < "$RUN/logs/${KEY}_local_sizes.txt") files)"
}

case "$1" in
  setup) setup ;;
  smoke)  # 64 SST-2 rows: extraction, upstream check (exact), one LR fit, packaging (no upload)
    RUN=$RUN/smoke; mkdir -p "$RUN/jobs" "$RUN/results"
    extract --datasets sst2 --limit 64
    verify
    printf 'dataset,layer,pooling,probe\nsst2,3,mean,logistic-regression\nsst2,3,last-token,logistic-regression\n' > "$RUN/jobs/${KEY}__t.csv"
    fit t
    "$VENV/bin/python" scripts/llamas_feelings/package_bucket.py --feats "$RUN/feats/$KEY" --workdir "$RUN/work/$KEY" \
      --results "$RUN/results/${KEY}__t.csv" --model "${ID[$KEY]}" --model-key "$KEY" --out "$RUN/bucket/$KEY/public"
    grep -h compat_shim "$RUN/feats/$KEY"/*.json | sort | uniq -c
    grep -h token_positions "$RUN/feats/$KEY"/*.json | sort | uniq -c
    find "$RUN/bucket" -type f | wc -l ;;
  all)
    FAIL="$RUN/logs/failures.txt"; : > "$FAIL"
    fail() { echo "$*" | tee -a "$FAIL"; }
    extract > "$RUN/logs/extract_$KEY.log" 2>&1 || { fail "extract failed"; exit 1; }
    if ! verify > "$RUN/logs/verify_$KEY.log" 2>&1 || grep -q "'exact': False" "$RUN/logs/verify_$KEY.log"; then
      fail "upstream check failed (see log)"
    fi
    echo "$KEY extracted"
    package_upload cache > "$RUN/logs/upload_cache_$KEY.log" 2>&1 && echo "$KEY caches uploaded" || fail "cache upload failed"
    make_jobs
    (  # periodic probe upload; a pass that reads a half-written weights file fails and is retried
      set +e
      while :; do
        sleep 600
        package_upload probes >> "$RUN/logs/upload_probes_$KEY.log" 2>&1 \
          || echo "periodic upload pass failed (retried next pass)" >> "$RUN/logs/upload_probes_$KEY.log"
      done
    ) &
    loop=$!
    trap 'kill "$loop" 2>/dev/null || true' EXIT
    # both job sets at once so the grid's long Emotion tail does not leave workers idle
    ( WORKERS=$((WORKERS - 6)); fit grid > "$RUN/logs/fit_${KEY}_grid.log" 2>&1 && echo "$KEY grid fits done" || fail "fit grid failed" ) &
    g=$!
    ( WORKERS=6; fit f1 > "$RUN/logs/fit_${KEY}_f1.log" 2>&1 && echo "$KEY f1 fits done" || fail "fit f1 failed" ) &
    f=$!
    wait "$g" || true; wait "$f" || true
    # fit_probes.py records per-job exceptions as error rows and exits 0: require every job to have a clean row
    for set in grid f1; do
      "$VENV/bin/python" - "$RUN/jobs/${KEY}__$set.csv" "$RUN/results/${KEY}__$set.csv" <<'E2' || fail "$set incomplete or has failed jobs"
import sys, pandas as pd
k = ["dataset", "layer", "pooling", "probe"]
j, r = pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2])
bad = r[r["error"].notna()]
ok = r[r["error"].isna()].drop_duplicates(k)
missing = len(j.merge(ok, on=k, how="left", indicator=True).query("_merge == 'left_only'"))
print(sys.argv[2], "rows", len(r), "errors", len(bad), "missing", missing)
sys.exit(1 if missing else 0)
E2
    done
    kill "$loop" 2>/dev/null || true; wait "$loop" 2>/dev/null || true
    if package_upload probes > "$RUN/logs/upload_final_$KEY.log" 2>&1 && grep -q "upload verified" "$RUN/logs/upload_final_$KEY.log"; then
      tail -1 "$RUN/logs/upload_final_$KEY.log"
    else
      fail "final upload or size check failed"
    fi
    if [ -s "$FAIL" ]; then echo "FINISHED WITH FAILURES:"; cat "$FAIL"; exit 1; fi
    echo "ALL DONE" ;;
  *) echo "usage: $0 setup|smoke|all <model-key>"; exit 2 ;;
esac
