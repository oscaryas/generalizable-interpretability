#!/usr/bin/env bash
# CPU smoke test of the NumProbe Section-3 pipeline (get_embeds -> refactor_embeds -> prober -> analysis -> draw)
# on a tiny Llama-tokenizer model and a stratified slice of data/raw.jsonl.
#
# Usage: scripts/numbers_linear/smoke_test.sh <upstream_dir> <work_dir> <python> [model_id] [revision] [n_train] [n_eval]
#   upstream_dir  external/numbers-linear (NumProbe @ 58d665128a73981d97dca0c9108441a5dce9e8cc, unmodified)
#   work_dir      scratch directory; receives a hashed, patched copy of src/ and all outputs
#   python        interpreter of a venv built from scripts/numbers_linear/requirements.txt
#
# The only change to upstream code is in the working copy, never in upstream_dir:
#   src/get_embeds.py: input_ids.cuda() -> input_ids.to(model.device)   (CPU execution; no effect on a GPU run)
set -euo pipefail
UP=$(cd "$1" && pwd); WORK=$2; PY=$3
MODEL_ID=${4:-JackFram/llama-160m}; REV=${5:-aca9b687d1425f863dcf5de9a4c96e3fe36266dd}
NTR=${6:-40}; NEV=${7:-10}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$WORK"; WORK=$(cd "$WORK" && pwd); cd "$WORK"

rm -rf src && cp -R "$UP/src" src
shasum -a 256 "$UP/src/get_embeds.py" > hashes.txt
sed -i.orig 's/input_ids = inputs\["input_ids"\].cuda()/input_ids = inputs["input_ids"].to(model.device)/' src/get_embeds.py
grep -q 'to(model.device)' src/get_embeds.py
shasum -a 256 src/get_embeds.py >> hashes.txt
diff src/get_embeds.py.orig src/get_embeds.py > patch.diff || true
rm src/get_embeds.py.orig

mkdir -p data model_weights
"$PY" "$HERE/make_slice.py" "$UP/data/raw.jsonl" data/slice.jsonl "$NTR" "$NEV"
MP=$("$PY" -c "from huggingface_hub import snapshot_download; print(snapshot_download('$MODEL_ID', revision='$REV', allow_patterns=['*.json','*.model','*.safetensors','*.bin','*.txt']))")
L=$("$PY" -c "import json; print(json.load(open('$MP/config.json'))['num_hidden_layers'])")
KEY=tiny
echo "model $MODEL_ID@$REV  layers $L  path $MP"

time "$PY" ./src/get_embeds.py --data_path ./data/slice.jsonl --output_path ./data/embeddings/$KEY \
    --model_path "$MP" --max_new_tokens 30 --num_layers "$L" --save_embeds
"$PY" ./src/refactor_embeds.py --data_path ./data/embeddings/$KEY --model_path "$MP" --out_path ./data/embeddings/$KEY
time "$PY" ./src/prober.py --data_path ./data/embeddings/$KEY --output_path ./model/$KEY \
    --num_layers "$L" --penalty ridge --logscale_prediction --alpha 0.1
"$PY" ./src/analysis.py --data_path ./data/embeddings/$KEY --format png --model_path ./model/$KEY \
    --output_path ./data/figures/$KEY --split test --penalty ridge --layer_count "$L" --logscale_prediction --target all

# draw.py hard-codes the three paper models; point all three names at the tiny run to exercise it unchanged.
for m in llama-2-7b llama-2-13b Mistral-7B; do ln -sfn "$WORK/data/figures/$KEY" "data/figures/$m"; done
"$PY" ./src/draw.py --data_path ./data/figures/ --out_path ./data/figures/ --format png --penalty ridge \
    --target all --tasks main,accuracy
"$PY" "$HERE/fig2_rows.py" data/figures "$KEY" "$L" fig2_rows.csv "$MODEL_ID"
ls data/figures/merged
