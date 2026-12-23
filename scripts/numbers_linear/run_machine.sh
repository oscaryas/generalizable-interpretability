#!/usr/bin/env bash
# NumProbe Fig 2/3 baseline on one A100 80 GB (run 22-23 Dec 2026). Launch with setsid so kernel interrupts
# cannot reach it:  setsid nohup bash run_machine.sh <root> > <root>/logs/driver.log 2>&1 &
# <root> holds scripts/numbers_linear/ (uploaded payload). Everything else is created here.
#
# Upstream code: NumProbe @ 58d665128a73981d97dca0c9108441a5dce9e8cc, unmodified, fp32 (upstream passes no
# torch_dtype), greedy, 30 new tokens, batch 1. compact_shim.py stores hidden states from a_last onward only
# (the positions upstream reads); its padding back makes probe inputs identical (checked on CPU, see report).
# Llama-2-7B and Mistral-7B extract concurrently on the one GPU (27 + 29 GB fp32); Llama-2-13B (52 GB) after.
# After each model's results and restaged cache are uploaded and verified (size-only re-plan shows nothing
# left to upload), its compact dump and weights are deleted to stay inside the 250 GB disk.
set -uo pipefail
ROOT=$(cd "$1" && pwd); cd "$ROOT"; mkdir -p logs
export PATH=$HOME/.local/bin:$PATH MPLBACKEND=Agg HF_HUB_ENABLE_HF_TRANSFER=1
export HF_TOKEN=$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^HF_TOKEN=//p')
S=$ROOT/scripts/numbers_linear; UP=$ROOT/NumProbe; PY=$ROOT/venv/bin/python
HFCLI="uvx --from huggingface_hub==2.8.0 hf"
COMMIT=58d665128a73981d97dca0c9108441a5dce9e8cc
BUCKET=hf://buckets/JinesisAutoInterp/generalizable-interpretability/numbers-linear/baseline
declare -A HF=( [llama-2-7b]=meta-llama/Llama-2-7b-hf [llama-2-13b]=meta-llama/Llama-2-13b-hf [Mistral-7B]=mistralai/Mistral-7B-v0.1 )
declare -A REV=( [llama-2-7b]=01c7f73d771dfac7d292323805ebc428287df4f9 [llama-2-13b]=5c31dfb671ce7cfe2d7bb7c04375e44c55e815b1 [Mistral-7B]=27d67f1b5f57dc0953326b2601d68371d40ea8da )
declare -A NL=( [llama-2-7b]=32 [llama-2-13b]=40 [Mistral-7B]=32 )
declare -A KEY=( [llama-2-7b]=llama-2-7b [llama-2-13b]=llama-2-13b [Mistral-7B]=mistral-7b )
stamp() { echo "[$(date -u +%FT%TZ)] $*  (disk $(df -h "$ROOT" | awk 'NR==2{print $5}'))"; }

# ---------------------------------------------------------------- setup
if [ ! -f "$UP/.ok" ]; then
  stamp setup
  rm -rf "$UP"
  git clone -q https://github.com/solitaryzero/NumProbe "$UP" && git -C "$UP" checkout -q $COMMIT || exit 1
  [ "$(git -C "$UP" rev-parse HEAD)" = $COMMIT ] || exit 1
  uv venv -q -p 3.11 "$ROOT/venv" && uv pip install -q --python "$PY" -r "$S/requirements.txt" hf_transfer==0.1.8 || exit 1
  touch "$UP/.ok"
fi
uv pip freeze --python "$PY" > logs/pip_freeze.txt; nvidia-smi > logs/nvidia_smi.txt; nproc > logs/nproc.txt; free -g >> logs/nproc.txt
for m in llama-2-7b Mistral-7B llama-2-13b; do
  [ -f "$ROOT/models/$m/.ok" ] && continue
  ( "$PY" -c "from huggingface_hub import snapshot_download as s; s('${HF[$m]}', revision='${REV[$m]}', local_dir='$ROOT/models/$m', allow_patterns=['*.json','*.model','*.safetensors'])" \
      > logs/download_$m.log 2>&1 && touch "$ROOT/models/$m/.ok" ) &
done
wait; for m in llama-2-7b Mistral-7B llama-2-13b; do [ -f "$ROOT/models/$m/.ok" ] || { stamp "DOWNLOAD FAILED $m"; exit 1; }; done
stamp downloads done

upload() {  # upload <local_dir> <model_key>; dry-run plan first, never --delete; verify by size-only re-plan
  local d=$1 k=$2
  $HFCLI buckets sync "$d" "$BUCKET/$k/public" --dry-run > "$ROOT"/logs/upload_plan_$k.jsonl 2>&1 || { stamp "UPLOAD PLAN FAILED $k"; return 1; }
  $HFCLI buckets sync "$d" "$BUCKET/$k/public" >> "$ROOT"/logs/upload_$k.log 2>&1 || { stamp "UPLOAD FAILED $k"; return 1; }
  $HFCLI buckets sync "$d" "$BUCKET/$k/public" --dry-run --ignore-times > "$ROOT"/logs/upload_verify_$k.jsonl 2>&1
  if grep -m1 header "$ROOT"/logs/upload_verify_$k.jsonl | grep -q '"uploads": 0,'; then stamp "uploaded+verified $k"; else stamp "UPLOAD VERIFY FAILED $k"; return 1; fi
}

extract() {
  local m=$1
  [ -f "$ROOT/emb/$m/.ok" ] && return 0
  stamp "extract $m start"
  "$PY" "$S/compact_shim.py" "$UP" extract --data_path "$UP/data/raw.jsonl" --output_path "$ROOT/emb/$m" \
     --model_path "$ROOT/models/$m" --max_new_tokens 30 --num_layers ${NL[$m]} --save_embeds > logs/extract_$m.log 2>&1 \
     && [ -f "$ROOT/emb/$m/test.data" ] && touch "$ROOT/emb/$m/.ok" && stamp "extract $m done" || { stamp "EXTRACT FAILED $m"; return 1; }
  rm -f "$ROOT/models/$m"/*.safetensors   # tokenizer/config stay for refactor_embeds.py
}

cpu_stage() {
  local m=$1 L=${NL[$1]} k=${KEY[$1]}
  local E=$ROOT/emb/$m F=$ROOT/fig/$m M=$ROOT/model/$m ST=$ROOT/stage/$k
  stamp "cpu $m start"
  cd "$UP" \
  && "$PY" ./src/refactor_embeds.py --data_path "$E" --model_path "$ROOT/models/$m" --out_path "$E" > "$ROOT/logs/refactor_$m.log" 2>&1 \
  && "$PY" "$S/compact_shim.py" "$UP" probe --data_path "$E" --output_path "$M" --num_layers $L --penalty ridge --logscale_prediction --alpha 0.1 > "$ROOT/logs/probe_$m.log" 2>&1 \
  && "$PY" "$S/compact_shim.py" "$UP" analysis --data_path "$E" --format pdf --model_path "$M" --output_path "$F" --split test --penalty ridge --layer_count $L --logscale_prediction --target all > "$ROOT/logs/analysis_$m.log" 2>&1 \
  && "$PY" "$S/fig2_rows.py" "$ROOT/fig" $m $L "$F/fig2_rows.csv" "${HF[$m]}" \
  && mkdir -p "$ST/run" && cp "$E"/*.data "$M/ridge/coefficient_scores.json" "$ST/run/" && cp -r "$F" "$ST/run/figures" \
  && cp "$ROOT"/logs/{extract,refactor,probe,analysis}_$m.log "$ROOT"/logs/{pip_freeze,nvidia_smi,nproc}.txt "$ST/run/" \
  || { stamp "CPU STAGE FAILED $m"; return 1; }
  stamp "cpu $m probes done"
  upload "$ST" $k
  "$PY" "$S/export_probes.py" "$E" "$M/ridge" "$F/ridge" "$ST/probes/fig2" $L "${HF[$m]}" "${REV[$m]}" $COMMIT > "$ROOT/logs/export_$m.log" 2>&1 \
  && "$PY" "$S/restage_cache.py" "$E" "$ST" "${HF[$m]}" "${REV[$m]}" $L float32 $COMMIT compact > "$ROOT/logs/restage_$m.log" 2>&1 \
  || { stamp "RESTAGE/EXPORT FAILED $m"; return 1; }
  upload "$ST" $k && rm -f "$E"/*.embeds && rm -rf "$ST/cache" && stamp "cpu stage $m done, dump freed"
}

( extract llama-2-7b && cpu_stage llama-2-7b ) &
( extract Mistral-7B && cpu_stage Mistral-7B ) &
sleep 120
while pgrep -f "compact_shim.py [^ ]+ extract" > /dev/null; do sleep 30; done   # GPU free again
( extract llama-2-13b && cpu_stage llama-2-13b ) &
wait
cd "$UP" && "$PY" ./src/draw.py --data_path "$ROOT/fig/" --out_path "$ROOT/fig/" --format pdf --penalty ridge --target all --tasks main,accuracy > "$ROOT/logs/draw.log" 2>&1
mkdir -p "$ROOT/stage/merged" && cp -r "$ROOT/fig/merged" "$ROOT/fig/overall_accuracy" "$ROOT"/logs "$ROOT/stage/merged/" 2>/dev/null
$HFCLI buckets sync "$ROOT/stage/merged" "$BUCKET/merged/public" >> "$ROOT"/logs/upload_merged.log 2>&1
stamp ALL DONE
