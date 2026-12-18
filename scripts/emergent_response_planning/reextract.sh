#!/usr/bin/env bash
# Rebuild the activations of a model whose features were deleted before upload (disk full while
# bucket uploads were blocked, 16 Dec). Responses and labels come back from the bucket, so
# nothing is regenerated; upstream get_hidden_representations.py re-extracts the features, and
# only the cache/ part of the package is uploaded (run/ and probes/ in the bucket stay as they are).
# Usage: HF_TOKEN=... setsid nohup reextract.sh <model-key> > logs/reextract_<key>.log 2>&1 &
set -eu
cd "${ERP_ROOT:-/root/erp}"
KEY=$1
B=hf://buckets/JinesisAutoInterp/generalizable-interpretability/emergent-response-planning
PHASE=$(venv-ext/bin/python -c "import sys; sys.path.insert(0,'scripts'); from package_erp import BASELINE; print('baseline' if '$KEY' in BASELINE else 'extensions')")
HF=venv-ext/bin/hf
for sub in responses labeled_responses; do
  $HF buckets sync "$B/$PHASE/$KEY/public/run/$sub" "upstream/data/$sub" --include "*.pkl"
done
for i in 1 2 3; do
  venv-base/bin/python scripts/run_erp.py check "$KEY" && break
  ERP_STAGES=features venv-base/bin/python scripts/run_erp.py prepare "$KEY" || true
done
venv-base/bin/python scripts/run_erp.py check "$KEY"
venv-ext/bin/python - "$KEY" <<'PY'
import shutil, subprocess, sys
sys.path.insert(0, "scripts")
import package_erp as P
key = sys.argv[1]
out = P.package(key)
shutil.rmtree(out / "run", ignore_errors=True)
shutil.rmtree(out / "probes", ignore_errors=True)
ok = P.upload(key, out)
phase = out.parent.parent.name
subprocess.run([str(P.ROOT / "venv-ext/bin/hf"), "buckets", "sync", str(P.ROOT / "logs" / key),
                f"{P.BUCKET}/{phase}/{key}/public/run/logs_reextract_2026-12-18"], check=True)
sys.exit(0 if ok else 1)
PY
touch "logs/reextracted_$KEY"
echo "$(date +%H:%M) $KEY re-extracted and uploaded"
