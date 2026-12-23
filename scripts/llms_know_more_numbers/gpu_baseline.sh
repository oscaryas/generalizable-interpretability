#!/usr/bin/env bash
# GPU baseline for Table 1 + Fig 4 (not yet run). Executes upstream VCY019/Numeracy-Probing @ 9e1be04b unchanged.
#
# Phase A (primary, per model): int_sci_compare only, which is the dataset behind Table 1 and Fig 4
#   1. get_embeds.py --embed_types last_token on train/val/test (11,200 forward passes, fp16 as upstream hardcodes)
#   2. verbalization.py one-shot on test (1,600 greedy generations, max_new_tokens=40)
# Phase B (PHASE_B=1): offset_0/offset_1 caches too (regression probes, Fig 1/2) and dec_sci_compare.
# Probes (train_probe.py, sklearn, CPU only) can run here or locally from the pushed caches.
#
# Usage on the GPU box, from a checkout of this repo with external/llms-know-more-numbers vendored:
#   export HF_TOKEN=...   # Llama-2 / Llama-3.1 are gated
#   bash scripts/llms_know_more_numbers/gpu_baseline.sh <python> <run_dir> [model_id:layers ...]
set -euo pipefail
PY=${1:?python}; RUN=${2:?run_dir}; shift 2
HERE=$(cd "$(dirname "$0")" && pwd)
UP=$(cd "$HERE/../../external/llms-know-more-numbers" && pwd)
MODELS=("$@")
if [ ${#MODELS[@]} -eq 0 ]; then
  MODELS=(  # upstream scripts/get_embeds.sh list; revisions = HF main on 22 Dec 2026 (unpinned upstream)
    "mistralai/Mistral-7B-v0.1:32"
    "allenai/OLMo-2-1124-7B-Instruct:32"
    "meta-llama/Llama-2-7b-hf:32"
    "Qwen/Qwen3-8B:36"
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B:28"
    "deepseek-ai/DeepSeek-R1-Distill-Llama-8B:32"
    "meta-llama/Llama-3.1-8B-Instruct:32"
  )
fi
DATASETS=(int_sci_compare); EMBED=(last_token)
if [ "${PHASE_B:-0}" = 1 ]; then DATASETS=(int_sci_compare dec_sci_compare); EMBED=(all); fi

mkdir -p "$RUN"; cd "$RUN"
[ -d data/int_sci_compare ] || "$PY" "$UP/src/construct_data.py" --all --output_dir data/
shasum -a 256 data/*/*.jsonl | tee data_sha256.txt   # must match data/results/llms-know-more-numbers/synthetic_data_sha256.txt

for mc in "${MODELS[@]}"; do
  IFS=':' read -r model nl <<< "$mc"; name=$(basename "$model")
  "$PY" -c "from huggingface_hub import HfApi; print('$model', HfApi().model_info('$model').sha)" | tee -a model_revisions.txt
  for ds in "${DATASETS[@]}"; do
    for split in train val test; do
      out="embeddings/$name/$ds/$split"
      [ -f "$out/.done" ] && continue
      "$PY" "$UP/src/get_embeds.py" --data_path "data/$ds/$split.jsonl" --output_path "$out" \
          --model_path "$model" --num_layers "$nl" --embed_types "${EMBED[@]}" && touch "$out/.done"
    done
    vout="verbalization-test/$name"
    [ -f "$vout/$ds.jsonl" ] || "$PY" "$UP/src/verbalization.py" --data_path "data/$ds/test.jsonl" \
        --model_path "$model" --output_path "$vout" --use_icl
  done
done
