#!/usr/bin/env bash
# Streamed pipeline for one model: generation, labels+features and probing overlap per dataset.
#   * SPLIT=1: a generation worker (vLLM, ERP_GEN_MEM of the GPU) runs ahead through all 12
#     datasets while a feature worker labels + extracts each dataset as soon as its responses
#     exist (needs a GPU with room for both models: 80 GB for Gemma-4-12B).
#     SPLIT=0: one worker does responses -> labels -> features per dataset (40 GB GPUs).
#   * probe worker: each task (train + cross-test dataset pair) is probed as soon as both of
#     its datasets have features, instead of waiting for all 12 datasets.
#   * final pass: re-runs any missing step, then the full probe set (finished jobs are skipped);
#     logs/probed_<key> is written only when everything succeeded (upload_watch.sh keys on it).
# Usage: setsid nohup stream_pipeline.sh <model-key> <probe-jobs> <split 0|1> > logs/stream_<key>.log 2>&1 &
set -u
cd "${ERP_ROOT:-/root/erp}"
KEY=$1; JOBS=$2; SPLIT=${3:-0}
PY="venv-base/bin/python scripts/run_erp.py"
mkdir -p logs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DSETS="ultrachat alpaca_eval gsm8k MATH TinyStories ROCStories commonsense_qa social_i_qa medmcqa ai2_arc-Challenge CREAK fever"
TASKS="token_length:ultrachat:alpaca_eval cot_reasoning:gsm8k:MATH story_continuation:TinyStories:ROCStories multiple_choice_selection:commonsense_qa:social_i_qa multiple_choice:medmcqa:ai2_arc-Challenge truthfulness:CREAK:fever"
ts() { date +%H:%M; }

if [ "$SPLIT" = 1 ]; then
  ( ERP_STAGES=responses ERP_VLLM_MEM=${ERP_GEN_MEM:-0.45} $PY prepare "$KEY"; touch "logs/gen_done_$KEY" ) &
  ( for d in $DSETS; do
      until $PY has "$KEY" responses "$d"; do
        [ -f "logs/gen_done_$KEY" ] && ! $PY has "$KEY" responses "$d" && break
        sleep 30
      done
      $PY has "$KEY" responses "$d" || { echo "$(ts) no responses for $d, left to final pass"; continue; }
      ERP_STAGES=labels,features $PY prepare "$KEY" "$d"
      echo "$(ts) features $d: $($PY has "$KEY" features "$d" && echo ok || echo MISSING)"
    done; touch "logs/feat_done_$KEY" ) &
else
  ( for d in $DSETS; do ERP_VLLM_MEM=${ERP_GEN_MEM:-0.6} $PY prepare "$KEY" "$d"; echo "$(ts) prepared $d"; done
    touch "logs/feat_done_$KEY" ) &
fi

( for t in $TASKS; do
    IFS=: read -r tmpl tr te <<< "$t"
    until $PY has "$KEY" features "$tr" "$te"; do
      [ -f "logs/feat_done_$KEY" ] && ! $PY has "$KEY" features "$tr" "$te" && break
      sleep 60
    done
    $PY has "$KEY" features "$tr" "$te" || { echo "$(ts) skip probing $tmpl for now"; continue; }
    echo "$(ts) probing $tmpl"
    $PY probe "$KEY" --jobs "$JOBS" --tasks "$tmpl" || echo "$(ts) probe $tmpl had failures (final pass retries)"
  done ) &
wait

echo "$(ts) final pass"
for i in 1 2; do $PY check "$KEY" && break; ERP_VLLM_MEM=${ERP_GEN_MEM:-0.6} $PY prepare "$KEY"; done
if $PY check "$KEY" && { $PY probe "$KEY" --jobs "$JOBS" || $PY probe "$KEY" --jobs "$JOBS"; }; then
  touch "logs/probed_$KEY"; echo "$(ts) $KEY probed"
else
  touch "logs/probe_failed_$KEY"; echo "$(ts) $KEY FAILED"
fi
