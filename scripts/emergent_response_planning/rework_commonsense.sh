#!/usr/bin/env bash
# Redo CommonsenseQA labels/features/probes for a model labeled before erp_compat item 12
# (CommonsenseQA classes fixed to A-C).  Old files go to superseded/csqa_top3/ (not deleted).
# Waits for >= 24 GB free GPU memory before feature extraction (vLLM and probes share the GPU).
# Usage: setsid nohup rework_commonsense.sh <model-key> &
set -u
cd "${ERP_ROOT:-/root/erp}"
K=$1
D=upstream/data
S=superseded/csqa_top3
mkdir -p $S
for f in $D/labeled_responses/commonsense_qa/*_${K}_labeled_responses.pkl \
         $D/features/commonsense_qa/*_${K}_layer_wise.pt $D/features/commonsense_qa/*_${K}_tmp_layer_wise_*.pt \
         $D/probe_states/commonsense_qa/*/*_${K}_layer_* \
         $D/results/commonsense_qa/*/*_${K}_results.json $D/results/commonsense_qa_social_i_qa/*/*_${K}_results.json; do
  [ -e "$f" ] || continue
  mkdir -p "$S/$(dirname "${f#$D/}")"; mv "$f" "$S/${f#$D/}"
done
echo "$(date +%H:%M) moved old CommonsenseQA files of $K to $S"
for i in $(seq 1 72); do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if [ "$free" -ge 24000 ]; then
    venv-base/bin/python scripts/run_erp.py prepare "$K" commonsense_qa && break
  fi
  echo "$(date +%H:%M) waiting (free ${free} MiB, attempt $i)"; sleep 300
done
if venv-base/bin/python scripts/run_erp.py check "$K"; then
  rm -f "logs/probe_failed_$K"; echo "$(date +%H:%M) $K CommonsenseQA redone"
else
  echo "$(date +%H:%M) $K CommonsenseQA rework FAILED"
fi
