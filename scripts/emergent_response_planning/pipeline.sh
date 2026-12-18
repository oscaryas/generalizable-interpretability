#!/usr/bin/env bash
# Prepare models one after another; probe each model as soon as its data is ready, while
# the next model prepares (GPU shared: vLLM at ERP_VLLM_MEM, probes are small MLPs).
# Usage: setsid nohup pipeline.sh <probe-jobs> <model-key>... &
# (own session: a SIGINT to the launching Jupyter kernel once killed vLLM mid-run)
set -u
ERP_ROOT=${ERP_ROOT:-/root/erp}
cd "$ERP_ROOT"
JOBS=$1; shift
mkdir -p logs
(
  for k in "$@"; do
    venv-base/bin/python scripts/run_erp.py prepare "$k" && touch "logs/prepared_$k"
  done
) > logs/prepare_all.log 2>&1 &
(
  for k in "$@"; do
    while [ ! -f "logs/prepared_$k" ]; do sleep 60; done
    venv-base/bin/python scripts/run_erp.py probe "$k" --jobs "$JOBS" && touch "logs/probed_$k"
  done
) > logs/probe_all.log 2>&1 &
wait
