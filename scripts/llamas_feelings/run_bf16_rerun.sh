#!/usr/bin/env bash
# LLaMAs Have Feelings Too: bf16 rerun at the authors' extraction settings (batch 32, unmodified
# upstream pooling path, all layers), probe refits, and upload to the HF bucket in the spec layout.
#
# Run from the synced repo root on the GPU machine:
#   bash scripts/llamas_feelings/run_bf16_rerun.sh setup|smoke|all
# Steps are resumable: extraction skips finished (dataset, split) files and fit_probes skips finished jobs.
set -euo pipefail

ROOT=$(pwd)
UP=$ROOT/external/llm-sentimentprober/src
RUN=$ROOT/artifacts/llamas-bf16          # gitignored: survives remote-kernels sync
VENV=$RUN/venv
BUCKET=hf://buckets/JinesisAutoInterp/generalizable-interpretability/llamas-feelings/baseline
mkdir -p "$RUN/logs"

# HF_TOKEN: forwarded by remote-kernels (inherit-env) into the container environment; kernels don't inherit it
if [ -z "${HF_TOKEN:-}" ]; then
  HF_TOKEN=$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^HF_TOKEN=//p'); export HF_TOKEN
fi
[ -n "$HF_TOKEN" ] || { echo "HF_TOKEN missing"; exit 1; }
export MPLBACKEND=Agg HF_HUB_ENABLE_HF_TRANSFER=1 TOKENIZERS_PARALLELISM=false PATH="$HOME/.local/bin:$PATH"

MODELS=(
  "meta-llama/Llama-3.2-1B-Instruct|llama-3.2-1b-instruct|9213176726f574b556790deb65791e0c5aa438b6"
  "meta-llama/Llama-3.2-3B-Instruct|llama-3.2-3b-instruct|0cb88a4f764b7a12671c53f0838cd831a0843b95"
  "meta-llama/Llama-3.1-8B-Instruct|llama-3.1-8b-instruct|0e9e39f249a16976918f6564b8830bc894c89659"
)
WORKERS=${WORKERS:-28}   # nproc reports host cores; the container quota is lower

setup() {
  command -v uv >/dev/null || pip install -q uv
  [ -x "$VENV/bin/python" ] || uv venv -q -p 3.12 "$VENV"
  # versions recorded for the first run (run_manifest.json), so only hardware/dtype/batch change
  uv pip install -q -p "$VENV/bin/python" --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0
  uv pip install -q -p "$VENV/bin/python" transformers==4.51.3 datasets==3.5.0 scikit-learn==1.6.1 numpy==2.2.5 \
    pandas==2.2.3 matplotlib==3.10.1 optuna==4.3.0 seaborn==0.13.2 xgboost==3.0.0 lightgbm==4.6.0 \
    accelerate==1.6.0 nltk==3.9.1 evaluate==0.4.3 sentencepiece==0.2.0 protobuf==5.29.4 tiktoken==0.9.0 \
    safetensors==0.5.3 huggingface_hub==0.30.2 hf_transfer joblib
  # bucket commands need a recent hub CLI; keep it out of the pinned env
  uv tool install -q "huggingface_hub[hf_xet]>=1.20" --force >/dev/null
  for m in "${MODELS[@]}"; do
    IFS='|' read -r id key rev <<<"$m"
    dir="$UP/models/${id//\//_}"
    [ -f "$dir/config.json" ] || "$VENV/bin/python" -c "
from huggingface_hub import snapshot_download
snapshot_download('$id', revision='$rev', local_dir='$dir', ignore_patterns=['original/*'])"
  done
  "$VENV/bin/python" - <<'E'
import torch, transformers
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0),
      "cc", torch.cuda.get_device_capability(0), "transformers", transformers.__version__)
E
}

extract() {  # $1 = model spec, extra args forwarded
  IFS='|' read -r id key rev <<<"$1"; shift
  "$VENV/bin/python" scripts/llamas_feelings/extract_features.py --upstream "$UP" --model "$id" \
    --model-key "$key" --revision "$rev" --batch-size 32 --out "$RUN/feats/$key" "$@"
}

verify() {
  IFS='|' read -r id key rev <<<"$1"
  "$VENV/bin/python" scripts/llamas_feelings/verify_extract.py --upstream "$UP" --model "$id" \
    --feats "$RUN/feats/$key" --dataset sst2 --split test --n 64 --layers 0 3 5 12 \
    --out "$RUN/feats/$key/verify_extract_sst2_test.json"
}

fit() {
  IFS='|' read -r id key rev <<<"$1"
  for set in t3 grid f1; do
    "$VENV/bin/python" scripts/llamas_feelings/fit_probes.py --upstream "$UP" --workdir "$RUN/work/$key" \
      --feats "$RUN/feats/$key" --model "$id" --model-key "$key" --jobs "$RUN/jobs/${key}__${set}.csv" \
      --out "$RUN/results/${key}__${set}.csv" --workers "$WORKERS"
  done
}

package_upload() {  # $1 = model spec, $2.. = parts (cache probes); additive sync, never --delete
  IFS='|' read -r id key rev <<<"$1"; shift
  local parts=("${@:-cache probes}")
  local out="$RUN/bucket/$key/public"
  "$VENV/bin/python" scripts/llamas_feelings/package_bucket.py --feats "$RUN/feats/$key" \
    --workdir "$RUN/work/$key" --results "$RUN"/results/"${key}"__*.csv --model "$id" --model-key "$key" \
    --out "$out" --parts ${parts[@]}
  # run records travel with the probes: result CSVs, job lists, upstream check, logs
  mkdir -p "$out/run"
  cp -f "$RUN"/results/"${key}"__*.csv "$RUN"/jobs/"${key}"__*.csv "$out/run/" 2>/dev/null || true
  cp -f "$RUN/feats/$key"/verify_extract_*.json "$RUN"/logs/*"$key"*.log "$out/run/" 2>/dev/null || true
  hf buckets sync "$out" "$BUCKET/$key/public"
  # size check: every local file must exist remotely with the same size
  hf buckets ls "${BUCKET#hf://buckets/}/$key/public" -R | awk '{print $1, $NF}' \
    | sed "s#llamas-feelings/baseline/$key/public/##" | sort -k2 > "$RUN/logs/${key}_remote_sizes.txt"
  (cd "$RUN/bucket/$key/public" && find . -type f -printf '%s %P\n' | sort -k2) > "$RUN/logs/${key}_local_sizes.txt"
  diff "$RUN/logs/${key}_local_sizes.txt" "$RUN/logs/${key}_remote_sizes.txt" \
    && echo "$key: upload verified ($(wc -l < "$RUN/logs/${key}_local_sizes.txt") files)"
}

case "${1:-all}" in
  setup) setup ;;
  smoke)  # 64 rows of SST-2 on 1B: extraction, upstream check, one probe, packaging (no upload)
    m=${MODELS[0]}; IFS='|' read -r id key rev <<<"$m"
    RUN=$RUN/smoke
    extract "$m" --datasets sst2 --limit 64
    verify "$m" || true
    mkdir -p "$RUN/jobs" "$RUN/results"
    printf 'dataset,layer,pooling,probe\nsst2,3,mean,logistic-regression\nsst2,3,last-token,cnn\nsst2,3,mean,non-linear-svm\n' \
      > "$RUN/jobs/${key}__t3.csv"
    "$VENV/bin/python" scripts/llamas_feelings/fit_probes.py --upstream "$UP" --workdir "$RUN/work/$key" \
      --feats "$RUN/feats/$key" --model "$id" --model-key "$key" --jobs "$RUN/jobs/${key}__t3.csv" \
      --out "$RUN/results/${key}__t3.csv" --workers 3
    "$VENV/bin/python" scripts/llamas_feelings/package_bucket.py --feats "$RUN/feats/$key" \
      --workdir "$RUN/work/$key" --results "$RUN/results/${key}__t3.csv" --model "$id" --model-key "$key" \
      --out "$RUN/bucket/$key/public"
    find "$RUN/bucket" -type f | head -20 ;;
  all)
    mkdir -p "$RUN/jobs" "$RUN/results"
    rm -f "$RUN"/jobs/*_manual.csv   # hand-trimmed lists from an earlier run would shadow these in analyze_bf16.py
    "$VENV/bin/python" scripts/llamas_feelings/make_jobs.py "$RUN/jobs" full
    # GPU chain: extract -> upstream check -> upload that model's caches immediately.
    # Each model's probe fitting starts as soon as its features exist and runs alongside the others
    # (single long cells otherwise leave most workers idle). A background loop uploads finished
    # probes and run records every 10 minutes, so a lost machine loses at most 10 minutes of fits.
    # Success markers are written only on success; every failure is appended to $FAIL, and the
    # run exits non-zero if $FAIL is non-empty.
    FAIL="$RUN/logs/failures.txt"; : > "$FAIL"
    fail() { echo "$*" | tee -a "$FAIL"; }
    (
      set +e
      for m in "${MODELS[@]}"; do
        IFS='|' read -r id key rev <<<"$m"
        if ! extract "$m" > "$RUN/logs/extract_$key.log" 2>&1; then fail "extract failed for $key"; continue; fi
        if ! verify "$m" > "$RUN/logs/verify_$key.log" 2>&1 \
           || grep -q "'exact': False" "$RUN/logs/verify_$key.log"; then
          fail "upstream check failed for $key (see log)"
        fi
        touch "$RUN/logs/extracted_$key"; echo "$key extracted"
        if package_upload "$m" cache > "$RUN/logs/upload_cache_$key.log" 2>&1; then
          touch "$RUN/logs/cached_$key"; echo "$key caches uploaded"
        else
          fail "cache upload failed for $key"
        fi
      done
    ) &
    ext=$!
    fits=()
    for m in "${MODELS[@]}"; do
      IFS='|' read -r id key rev <<<"$m"
      (
        set +e
        while [ ! -e "$RUN/logs/extracted_$key" ]; do
          kill -0 "$ext" 2>/dev/null || { fail "no features for $key; fits skipped"; exit 1; }
          sleep 30
        done
        if fit "$m" > "$RUN/logs/fit_$key.log" 2>&1; then
          touch "$RUN/logs/fitted_$key"; echo "$key fits done"
        else
          fail "fit failed for $key"
        fi
      ) &
      fits+=($!)
    done
    # Periodic probe upload. Tolerates failures: upstream rewrites a cell's weights file in place when
    # the same cell appears in several job sets, so a pass can read a half-written file; that pass
    # fails, is logged, and the next pass (and the final one) picks the file up again.
    (
      set +e
      while :; do
        sleep 600
        for m in "${MODELS[@]}"; do
          IFS='|' read -r id key rev <<<"$m"
          # only after the cache upload finished: the sync covers the whole model folder
          [ -e "$RUN/logs/cached_$key" ] || continue
          package_upload "$m" probes >> "$RUN/logs/upload_probes_$key.log" 2>&1 \
            || echo "periodic upload pass failed for $key (retried next pass)" >> "$RUN/logs/upload_probes_$key.log"
        done
      done
    ) &
    loop=$!
    trap 'kill "$loop" 2>/dev/null || true' EXIT
    for p in "${fits[@]}"; do wait "$p" || true; done
    wait "$ext" || true
    kill "$loop" 2>/dev/null || true; wait "$loop" 2>/dev/null || true
    for m in "${MODELS[@]}"; do   # final pass, after every fit has finished: no concurrent writers
      IFS='|' read -r id key rev <<<"$m"
      [ -e "$RUN/logs/cached_$key" ] || { fail "final upload skipped for $key (no cache upload)"; continue; }
      if package_upload "$m" probes > "$RUN/logs/upload_final_$key.log" 2>&1 \
         && grep -q "upload verified" "$RUN/logs/upload_final_$key.log"; then
        tail -1 "$RUN/logs/upload_final_$key.log"
      else
        fail "final upload or size check failed for $key"
      fi
    done
    if [ -s "$FAIL" ]; then echo "FINISHED WITH FAILURES:"; cat "$FAIL"; exit 1; fi
    echo "ALL DONE" ;;
esac
