#!/usr/bin/env bash
# CPU step after gpu_baseline.sh: upstream train_probe.py (classification, last_token) per model,
# then the Table 1 / Fig 4 summary with every candidate layer rule. Needs ~16 GB RAM per model
# (all 32-36 layers x 11,200 rows x hidden are loaded at once).
# Usage: train_probes.sh <python> <run_dir> [name:layers ...]
set -euo pipefail
PY=${1:?python}; RUN=${2:?run_dir}; shift 2
HERE=$(cd "$(dirname "$0")" && pwd)
UP=$(cd "$HERE/../../external/llms-know-more-numbers" && pwd)
MODELS=("$@")
[ ${#MODELS[@]} -eq 0 ] && MODELS=(DeepSeek-R1-Distill-Llama-8B:32 DeepSeek-R1-Distill-Qwen-7B:28 Llama-2-7b-hf:32
  Llama-3.1-8B-Instruct:32 Mistral-7B-v0.1:32 OLMo-2-1124-7B-Instruct:32 Qwen3-8B:36)
cd "$RUN"
for mc in "${MODELS[@]}"; do
  IFS=':' read -r name nl <<< "$mc"
  [ -f "results/$name/int_sci_compare/classification/last_token/test_results.json" ] && continue
  "$PY" "$UP/src/train_probe.py" --data_dir data/int_sci_compare --embed_dir "embeddings/$name/int_sci_compare" \
      --num_layers "$nl" --model_name "$name" --output_dir results --probe_types classification --eval_test
done
"$PY" "$HERE/table1_from_results.py" --results_dir results --verbalization_dir verbalization-test \
    --models "${MODELS[@]}" --out table1_replication_raw.csv --fig4_out fig4_replication_raw.csv
