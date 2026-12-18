#!/usr/bin/env bash
# Probe each model once its data is complete, then mark logs/probed_<key>.
# Replaces the probe half of pipeline.sh when it has to be restarted separately.
#  * a model is probed when logs/prepared_<key> exists and `run_erp.py check` passes, in whatever
#    order models become ready (one incomplete model does not block the others);
#  * once no `run_erp.py prepare` is running any more (the prepare loop is done, so vLLM has the
#    memory it needs), incomplete models are re-prepared here, at most twice each;
#  * a failed probe run is retried once (finished jobs are skipped), then left marked probe_failed_.
# Usage: ERP_VLLM_MEM=0.6 setsid nohup probe_loop.sh <probe-jobs> <model-key>... &
set -u
cd "${ERP_ROOT:-/root/erp}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
JOBS=$1; shift
PY=venv-base/bin/python
declare -A tries reprep
while :; do
  left=0; did=0
  for k in "$@"; do
    [ -f "logs/probed_$k" ] || [ -f "logs/probe_failed_$k" ] && continue
    left=1
    if [ -f "logs/prepared_$k" ] && $PY scripts/run_erp.py check "$k"; then
      echo "$(date +%H:%M) probing $k"
      if $PY scripts/run_erp.py probe "$k" --jobs "$JOBS"; then
        touch "logs/probed_$k"
      else
        tries[$k]=$(( ${tries[$k]:-0} + 1 ))
        [ "${tries[$k]}" -ge 2 ] && touch "logs/probe_failed_$k"
      fi
      did=1; break
    elif [ "${reprep[$k]:-0}" -lt 2 ] && ! pgrep -f "run_erp.py prepare" >/dev/null \
         && sleep 90 && ! pgrep -f "run_erp.py prepare" >/dev/null; then  # not between two prepares
      reprep[$k]=$(( ${reprep[$k]:-0} + 1 ))
      echo "$(date +%H:%M) re-preparing $k (attempt ${reprep[$k]})"
      $PY scripts/run_erp.py prepare "$k" && touch "logs/prepared_$k"
      did=1; break
    fi
  done
  [ "$left" = 0 ] && break
  [ "$did" = 0 ] && sleep 60
done
echo "$(date +%H:%M) probe loop done"
