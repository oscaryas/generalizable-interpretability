#!/usr/bin/env bash
# CPU smoke test of the unmodified upstream pipeline (VCY019/Numeracy-Probing @ 9e1be04b).
#
#   construct_data.py  -> full int_sci_compare / dec_sci_compare (seed 0, 8000/1600/1600)
#   stride subsample   -> N_TRAIN / N_VAL / N_TEST rows per split (every k-th row, keeps all digit lengths)
#   get_embeds.py      -> all layers, offset_0 / offset_1 / last_token, with a small model
#   train_probe.py     -> regression, classification, regression_diff, --eval_test --cross_notation_eval
#   verbalization.py   -> one-shot verbalization on N_VERB test rows
#   table1_from_results.py -> Table 1 / Fig 4 style summary from the upstream result files
#
# Usage: smoke_test.sh <python-with-requirements.txt> <run_dir> [model_id] [num_layers]
# Upstream code is executed in place and never edited; all outputs go to <run_dir>.
# Model scripts run through cpu_launch.py, which hides CUDA/MPS so device_map="auto" resolves to CPU.
set -euo pipefail

PY=${1:?python}; RUN=${2:?run_dir}
MODEL=${3:-Qwen/Qwen3-0.6B}; NL=${4:-28}
N_TRAIN=${N_TRAIN:-200}; N_VAL=${N_VAL:-80}; N_TEST=${N_TEST:-80}; N_VERB=${N_VERB:-16}
HERE=$(cd "$(dirname "$0")" && pwd)
UP=$(cd "$HERE/../../external/llms-know-more-numbers" && pwd)
NAME=$(basename "$MODEL")
mkdir -p "$RUN"; cd "$RUN"

echo "== upstream tree sha256 (src/*.py)"; shasum -a 256 "$UP"/src/*.py | tee upstream_src.sha256

echo "== construct_data (full)"
"$PY" "$UP/src/construct_data.py" --all --output_dir data_full/ 2>&1 | tail -3
shasum -a 256 data_full/*/*.jsonl | tee data_sha256.txt

echo "== stride subsample"
"$PY" - "$N_TRAIN" "$N_VAL" "$N_TEST" <<'EOF'
import sys, os
n = dict(train=int(sys.argv[1]), val=int(sys.argv[2]), test=int(sys.argv[3]))
for ds in ["int_sci_compare", "dec_sci_compare"]:
    os.makedirs(f"data/{ds}", exist_ok=True)
    for split, k in n.items():
        rows = open(f"data_full/{ds}/{split}.jsonl").read().splitlines()
        step = len(rows) // k
        sub = rows[::step][:k]
        open(f"data/{ds}/{split}.jsonl", "w").write("\n".join(sub) + "\n")
        print(ds, split, len(rows), "->", len(sub))
EOF

DS=int_sci_compare
for split in train val test; do
  echo "== get_embeds $NAME $DS/$split"
  "$PY" "$HERE/cpu_launch.py" "$UP/src/get_embeds.py" --data_path "data/$DS/$split.jsonl" \
      --output_path "embeddings/$NAME/$DS/$split" --model_path "$MODEL" --num_layers "$NL" 2>&1 | grep -E "Completed|Error|error" || true
done

echo "== train_probe"
"$PY" "$UP/src/train_probe.py" --data_dir "data/$DS" --embed_dir "embeddings/$NAME/$DS" \
    --num_layers "$NL" --model_name "$NAME" --output_dir results \
    --probe_types regression classification regression_diff --eval_test --cross_notation_eval 2>&1 | grep -E "Loaded|Saved|completed" | tail -12

echo "== verbalization (one-shot, $N_VERB rows)"
head -n "$N_VERB" "data/$DS/test.jsonl" > "data/$DS/verb_test.jsonl"
"$PY" "$HERE/cpu_launch.py" "$UP/src/verbalization.py" --data_path "data/$DS/verb_test.jsonl" --model_path "$MODEL" \
    --output_path "verbalization-test/$NAME" --use_icl 2>&1 | grep -E "Overall accuracy|Total samples|Errors" || true

echo "== Table 1 / Fig 4 summary"
"$PY" "$HERE/table1_from_results.py" --results_dir results --verbalization_dir verbalization-test \
    --models "$NAME:$NL" --dataset "$DS" --out table1_summary.csv
