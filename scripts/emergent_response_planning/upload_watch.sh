#!/usr/bin/env bash
# Package, upload (verified) and clean up each model once its probes finish, in whatever order
# models finish.  An upload that fails verification is retried once; after that the model is
# marked upload_pending_ and disk is freed without losing anything that cannot be rebuilt:
# unselected probe states are deleted (selected ones stay in package/.../probes, every cell's
# scores stay in the results JSONs) and the packaged cache/ copy is dropped (features stay in
# upstream/data/features, so `package_erp.py <key> --upload --cleanup` can rebuild and upload later).
# ERP_DROP_FEATURES=1 also deletes the features then (disk-tight machines; rebuildable from the
# labeled responses with run_erp.py prepare).
# Needs HF_TOKEN with write access to the bucket.
# Usage: HF_TOKEN=... setsid nohup upload_watch.sh <model-key>... &
cd "${ERP_ROOT:-/root/erp}"
declare -A tries
while :; do
  left=0
  for k in "$@"; do
    [ -f "logs/uploaded_$k" ] || [ -f "logs/upload_pending_$k" ] && continue
    left=1
    [ -f "logs/probed_$k" ] || continue
    tries[$k]=$(( ${tries[$k]:-0} + 1 ))
    echo "$(date +%H:%M) packaging $k (attempt ${tries[$k]})"
    if venv-ext/bin/python scripts/package_erp.py "$k" --upload --cleanup; then
      touch "logs/uploaded_$k"
    elif [ "${tries[$k]}" -ge 2 ]; then
      echo "$(date +%H:%M) upload of $k failed twice: trimming, keeping features, marking upload_pending_$k"
      venv-ext/bin/python scripts/package_erp.py "$k" --no-cache --trim ${ERP_DROP_FEATURES:+--drop-features}
      rm -rf package/*/"$k"/public/cache
      touch "logs/upload_pending_$k"
    fi
  done
  [ "$left" = 0 ] && break
  sleep 120
done
echo "$(date +%H:%M) upload watch done"
