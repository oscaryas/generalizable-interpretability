#!/usr/bin/env bash
# upload_model.sh <model_dir_name> <model_key>: upload stage/<key> (dry-run plan, sync, size-only verify), then free the dump
set -uo pipefail
ROOT=/workspace/nl; m=$1; k=$2; cd $ROOT
export PATH=$HOME/.local/bin:$PATH HF_TOKEN=$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^HF_TOKEN=//p')
HF="uvx --from huggingface_hub==2.8.0 hf"; B=hf://buckets/JinesisAutoInterp/generalizable-interpretability/numbers-linear/baseline/$k/public
grep -q "^test done" logs/restage_$m.log || { echo "restage not finished"; exit 1; }
$HF buckets sync stage/$k $B --dry-run > logs/upload_plan_$k.jsonl 2>&1 || { echo PLAN FAILED; cat logs/upload_plan_$k.jsonl | tail -3; exit 1; }
grep -m1 header logs/upload_plan_$k.jsonl | cut -c1-300
$HF buckets sync stage/$k $B > logs/upload_$k.log 2>&1 || { echo SYNC FAILED; tail -3 logs/upload_$k.log; exit 1; }
$HF buckets sync stage/$k $B --dry-run --ignore-times > logs/upload_verify_$k.jsonl 2>&1
if grep -m1 header logs/upload_verify_$k.jsonl | grep -q '"uploads": 0,'; then
  echo "[$(date -u +%FT%TZ)] uploaded+verified $k" | tee -a logs/driver_uploads.log
  rm -f emb/$m/*.embeds && rm -rf stage/$k/cache && echo "freed dump $m"
else echo VERIFY FAILED; grep -m1 header logs/upload_verify_$k.jsonl; fi
