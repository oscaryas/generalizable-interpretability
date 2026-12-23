#!/usr/bin/env bash
# DRAFT, not yet executed. Baseline run of NumProbe Section 3 (Fig 2/3) on one GPU machine
# (A100 80 GB, >= 600 GB disk), upstream code unchanged, fp32 as in upstream (no torch_dtype given).
#
# Usage (on the machine, repo checkout at $UP = NumProbe @ 58d665128a73981d97dca0c9108441a5dce9e8cc):
#   HF_TOKEN=... scripts/numbers_linear/gpu_run.sh <UP> <python> [model_key ...]
# model_key in: llama-2-7b llama-2-13b Mistral-7B (upstream's own directory names, which draw.py expects)
set -euo pipefail
UP=$(cd "$1" && pwd); PY=$2; shift 2
HERE=$(cd "$(dirname "$0")" && pwd)
COMMIT=58d665128a73981d97dca0c9108441a5dce9e8cc
declare -A HF=( [llama-2-7b]=meta-llama/Llama-2-7b-hf [llama-2-13b]=meta-llama/Llama-2-13b-hf [Mistral-7B]=mistralai/Mistral-7B-v0.1 )
declare -A REV=( [llama-2-7b]=01c7f73d771dfac7d292323805ebc428287df4f9 [llama-2-13b]=5c31dfb671ce7cfe2d7bb7c04375e44c55e815b1 [Mistral-7B]=27d67f1b5f57dc0953326b2601d68371d40ea8da )
declare -A NL=( [llama-2-7b]=32 [llama-2-13b]=40 [Mistral-7B]=32 )
MODELS=("${@:-llama-2-7b llama-2-13b Mistral-7B}")
cd "$UP"; mkdir -p logs

probe_and_stage() {   # CPU stage; runs in the background while the next model extracts
  local m=$1 mp=$2 L=$3
  "$PY" ./src/refactor_embeds.py --data_path ./data/embeddings/$m --model_path "$mp" --out_path ./data/embeddings/$m
  "$PY" ./src/prober.py --data_path ./data/embeddings/$m --output_path ./model/$m --num_layers $L --penalty ridge --logscale_prediction --alpha 0.1
  "$PY" ./src/analysis.py --data_path ./data/embeddings/$m --format pdf --model_path ./model/$m --output_path ./data/figures/$m \
      --split test --penalty ridge --layer_count $L --logscale_prediction --target all
  "$PY" "$HERE/fig2_rows.py" ./data/figures $m $L ./data/figures/$m/fig2_rows.csv "${HF[$m]}"
  "$PY" "$HERE/restage_cache.py" ./data/embeddings/$m ./stage/$m "${HF[$m]}" "${REV[$m]}" $L float32 $COMMIT
  # push stage/$m to hf://buckets/JinesisAutoInterp/generalizable-interpretability/numbers-linear/baseline/$m/public
  # (cache/ + probes/ + run/ with *.data, results.json, coefficient_scores.json, logs), dry-run first, then
  # verify remote sizes before deleting ./data/embeddings/$m/*.embeds
}

for m in ${MODELS[@]}; do
  mp=$("$PY" -c "from huggingface_hub import snapshot_download; print(snapshot_download('${HF[$m]}', revision='${REV[$m]}', allow_patterns=['*.json','*.model','*.safetensors']))")
  /usr/bin/time -v "$PY" ./src/get_embeds.py --data_path ./data/raw.jsonl --output_path ./data/embeddings/$m \
      --model_path "$mp" --max_new_tokens 30 --num_layers ${NL[$m]} --save_embeds > logs/get_embeds_$m.log 2>&1
  probe_and_stage $m "$mp" ${NL[$m]} > logs/probe_$m.log 2>&1 &
done
wait
"$PY" ./src/draw.py --data_path ./data/figures/ --out_path ./data/figures/ --format pdf --penalty ridge --target all --tasks main,accuracy
