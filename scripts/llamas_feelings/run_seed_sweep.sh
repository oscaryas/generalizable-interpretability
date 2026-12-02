#!/usr/bin/env bash
# LLaMAs Have Feelings Too: seed sweep of the 36 Table 3 cells.
# Same extraction as the bf16 rerun (bf16, batch 32, unmodified upstream pooling, all layers); the
# features carry no seed. The probes are refitted with seeds $SEEDS (default 1 2 3 4; seed 42 is the
# bf16 rerun). The seed sets upstream's 80/20 train/val split, Optuna's TPE sampler, every
# random_state and torch init.
#
# Run from the repo root on the GPU machine, one machine per group of models:
#   bash scripts/llamas_feelings/run_seed_sweep.sh setup
#   bash scripts/llamas_feelings/run_seed_sweep.sh smoke
#   bash scripts/llamas_feelings/run_seed_sweep.sh all <model-key> [<model-key> ...]
# Bucket: llamas-feelings/baseline/<model>/public/seeds/{seed_<s>/probes/<ds>/*.pth+json, run/}
set -euo pipefail

ROOT=$(pwd)
UP=$ROOT/external/llm-sentimentprober/src
VENV=$ROOT/artifacts/llamas-bf16/venv     # built by run_bf16_rerun.sh setup (pinned versions)
RUN=$ROOT/artifacts/llamas-seeds
BUCKET=hf://buckets/JinesisAutoInterp/generalizable-interpretability/llamas-feelings/baseline
SEEDS=${SEEDS:-"1 2 3 4"}
WORKERS=${WORKERS:-28}
mkdir -p "$RUN/logs" "$RUN/jobs" "$RUN/results"

if [ -z "${HF_TOKEN:-}" ]; then
  HF_TOKEN=$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^HF_TOKEN=//p'); export HF_TOKEN
fi
[ -n "$HF_TOKEN" ] || { echo "HF_TOKEN missing"; exit 1; }
export MPLBACKEND=Agg HF_HUB_ENABLE_HF_TRANSFER=1 TOKENIZERS_PARALLELISM=false PATH="$HOME/.local/bin:$PATH"

declare -A ID REV
ID[llama-3.2-1b-instruct]=meta-llama/Llama-3.2-1B-Instruct;  REV[llama-3.2-1b-instruct]=9213176726f574b556790deb65791e0c5aa438b6
ID[llama-3.2-3b-instruct]=meta-llama/Llama-3.2-3B-Instruct;  REV[llama-3.2-3b-instruct]=0cb88a4f764b7a12671c53f0838cd831a0843b95
ID[llama-3.1-8b-instruct]=meta-llama/Llama-3.1-8B-Instruct;  REV[llama-3.1-8b-instruct]=0e9e39f249a16976918f6564b8830bc894c89659

extract() {  # $1 = key, extra args forwarded
  local key=$1; shift
  "$VENV/bin/python" scripts/llamas_feelings/extract_features.py --upstream "$UP" --model "${ID[$key]}" \
    --model-key "$key" --revision "${REV[$key]}" --batch-size 32 --out "$RUN/feats/$key" "$@"
}

verify() {
  local key=$1
  "$VENV/bin/python" scripts/llamas_feelings/verify_extract.py --upstream "$UP" --model "${ID[$key]}" \
    --feats "$RUN/feats/$key" --dataset sst2 --split test --n 64 --layers 0 3 5 12 \
    --out "$RUN/feats/$key/verify_extract_sst2_test.json"
}

seed_jobs() {  # Table 3 cells x seeds
  local key=$1
  "$VENV/bin/python" scripts/llamas_feelings/make_jobs.py "$RUN/jobs/base" >/dev/null
  "$VENV/bin/python" - "$RUN/jobs/base/${key}__t3.csv" "$RUN/jobs/${key}__t3seeds.csv" $SEEDS <<'E'
import sys, pandas as pd
t = pd.read_csv(sys.argv[1])
pd.concat([t.assign(seed=int(s)) for s in sys.argv[3:]]).to_csv(sys.argv[2], index=False)
print(sys.argv[2], len(t), "cells x", len(sys.argv[3:]), "seeds")
E
}

fit() {
  local key=$1
  "$VENV/bin/python" scripts/llamas_feelings/fit_probes.py --upstream "$UP" --workdir "$RUN/work/$key" \
    --feats "$RUN/feats/$key" --model "${ID[$key]}" --model-key "$key" --jobs "$RUN/jobs/${key}__t3seeds.csv" \
    --out "$RUN/results/${key}__t3seeds.csv" --workers "$WORKERS"
}

package_upload() {  # probes of every seed + run records; additive sync, never --delete
  local key=$1 out="$RUN/bucket/$key/public/seeds"
  for s in $SEEDS; do
    [ -d "$RUN/work/$key/seed_$s" ] && [ -s "$RUN/results/${key}__t3seeds.csv" ] || continue
    "$VENV/bin/python" - "$RUN/results/${key}__t3seeds.csv" "$RUN/results/${key}__t3_seed$s.csv" "$s" <<'E'
import sys, pandas as pd
d = pd.read_csv(sys.argv[1]); d[d["seed"] == int(sys.argv[3])].to_csv(sys.argv[2], index=False)
E
    "$VENV/bin/python" scripts/llamas_feelings/package_bucket.py --feats "$RUN/feats/$key" \
      --workdir "$RUN/work/$key/seed_$s" --results "$RUN/results/${key}__t3_seed$s.csv" --model "${ID[$key]}" \
      --model-key "$key" --out "$out/seed_$s" --parts probes --seed "$s"
  done
  mkdir -p "$out/run"
  cp -f "$RUN/results/${key}__t3seeds.csv" "$out/run/"
  cp -f "$RUN/jobs/${key}__t3seeds.csv" "$out/run/${key}__t3seeds_jobs.csv"   # same basename as the results file
  cp -f "$RUN/feats/$key"/verify_extract_*.json "$RUN"/logs/*"$key"*.log "$out/run/" 2>/dev/null || true
  hf buckets sync "$out" "$BUCKET/$key/public/seeds"
  hf buckets ls "${BUCKET#hf://buckets/}/$key/public/seeds" -R | awk '{print $1, $NF}' \
    | sed "s#llamas-feelings/baseline/$key/public/seeds/##" | sort -k2 > "$RUN/logs/${key}_remote_sizes.txt"
  (cd "$out" && find . -type f -printf '%s %P\n' | sort -k2) > "$RUN/logs/${key}_local_sizes.txt"
  diff "$RUN/logs/${key}_local_sizes.txt" "$RUN/logs/${key}_remote_sizes.txt" \
    && echo "$key: upload verified ($(wc -l < "$RUN/logs/${key}_local_sizes.txt") files)"
}

case "${1:-}" in
  setup) bash scripts/llamas_feelings/run_bf16_rerun.sh setup ;;
  smoke)  # 64 rows of SST-2 on 1B, two seeds of one cheap probe: seeds must reach the split/probe
    key=llama-3.2-1b-instruct; RUN=$RUN/smoke; mkdir -p "$RUN/jobs" "$RUN/results"
    extract "$key" --datasets sst2 --limit 64
    printf 'dataset,layer,pooling,probe,seed\nsst2,3,mean,logistic-regression,1\nsst2,3,mean,logistic-regression,2\nsst2,3,mean,cnn,1\n' \
      > "$RUN/jobs/${key}__t3seeds.csv"
    fit "$key"
    cat "$RUN/results/${key}__t3seeds.csv"
    find "$RUN/work/$key" -name '*_best.*' ;;
  all)
    shift; KEYS=("$@"); [ ${#KEYS[@]} -gt 0 ] || { echo "usage: all <model-key>..."; exit 2; }
    FAIL="$RUN/logs/failures.txt"; : > "$FAIL"
    fail() { echo "$*" | tee -a "$FAIL"; }
    for key in "${KEYS[@]}"; do seed_jobs "$key"; done
    # GPU chain extracts the models in turn; each model's fits start as soon as its features exist.
    (
      set +e
      for key in "${KEYS[@]}"; do
        if ! extract "$key" > "$RUN/logs/extract_$key.log" 2>&1; then fail "extract failed for $key"; continue; fi
        if ! verify "$key" > "$RUN/logs/verify_$key.log" 2>&1 \
           || grep -q "'exact': False" "$RUN/logs/verify_$key.log"; then
          fail "upstream check failed for $key (see log)"
        fi
        touch "$RUN/logs/extracted_$key"; echo "$key extracted"
      done
    ) &
    ext=$!
    fits=()
    for key in "${KEYS[@]}"; do
      (
        set +e
        while [ ! -e "$RUN/logs/extracted_$key" ]; do
          kill -0 "$ext" 2>/dev/null || { fail "no features for $key; fits skipped"; exit 1; }
          sleep 30
        done
        if fit "$key" > "$RUN/logs/fit_$key.log" 2>&1; then touch "$RUN/logs/fitted_$key"; echo "$key fits done"
        else fail "fit failed for $key"; fi
      ) &
      fits+=($!)
    done
    (  # periodic upload; a pass that reads a half-written weights file fails and is retried
      set +e
      while :; do
        sleep 600
        for key in "${KEYS[@]}"; do
          [ -e "$RUN/logs/extracted_$key" ] || continue
          package_upload "$key" >> "$RUN/logs/upload_$key.log" 2>&1 \
            || echo "periodic upload pass failed for $key (retried next pass)" >> "$RUN/logs/upload_$key.log"
        done
      done
    ) &
    loop=$!
    trap 'kill "$loop" 2>/dev/null || true' EXIT
    for p in "${fits[@]}"; do wait "$p" || true; done
    wait "$ext" || true
    kill "$loop" 2>/dev/null || true; wait "$loop" 2>/dev/null || true
    for key in "${KEYS[@]}"; do  # final pass after every writer has finished
      if package_upload "$key" > "$RUN/logs/upload_final_$key.log" 2>&1 \
         && grep -q "upload verified" "$RUN/logs/upload_final_$key.log"; then
        tail -1 "$RUN/logs/upload_final_$key.log"
      else
        fail "final upload or size check failed for $key"
      fi
    done
    if [ -s "$FAIL" ]; then echo "FINISHED WITH FAILURES:"; cat "$FAIL"; exit 1; fi
    echo "ALL DONE" ;;
  *) echo "usage: $0 setup|smoke|all <model-key>..."; exit 2 ;;
esac
