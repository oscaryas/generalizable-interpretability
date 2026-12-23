#!/usr/bin/env bash
# CPU smoke test of the authors' probing pipeline (format_input.py -> extract_hidden_states.py -> probe.py),
# run unchanged on a copy of the pinned checkout, with Qwen/Qwen3-0.6B (in the repo's model_map) and
# 8 records per cluster from raw_data/truthfulqa/Qwen3-8B. Tests that the code runs; not a replication.
#
# Usage: bash scripts/tool_necessity/smoke_test.sh <scratch_dir>
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
WORK="${1:?scratch dir}"
MODEL="Qwen/Qwen3-0.6B"
rm -rf "$WORK/repo" && mkdir -p "$WORK"
cp -R "$ROOT/external/tool-necessity" "$WORK/repo"
rm -rf "$WORK/repo/probe_weights_necessity" "$WORK/repo/probe_weights_action"   # probe.py writes here
python3 "$ROOT/scripts/tool_necessity/make_smoke_subset.py" "$WORK/repo" 8

# Environment built from the root requirements.txt (torch>=2.0, transformers>=4.30, accelerate>=0.20),
# with torch/transformers pinned to the vLLM 0.8.5 era; jinja2/numpy/tqdm come in as dependencies.
VENV="$WORK/venv"
[ -x "$VENV/bin/python" ] || uv venv -q -p 3.11 "$VENV"
uv pip install -q -p "$VENV/bin/python" "torch==2.6.0" "transformers==4.51.3" "accelerate==1.6.0" "jinja2" "numpy<2.3"
PY="$VENV/bin/python"
"$PY" -c "import torch, transformers, numpy; print('torch', torch.__version__, 'transformers', transformers.__version__, 'numpy', numpy.__version__)"

cd "$WORK/repo"
for c in necessary_called necessary_Notcalled unnecessary_called unnecessary_Notcalled; do
  "$PY" format_input.py --raw_data "raw_data/smoke/$c.json" --model "$MODEL" --output_dir data/smoke
done
LAYERS="$(python3 -c "print(','.join(map(str, range(1, 29))))")"
for c in necessary_called necessary_Notcalled unnecessary_called unnecessary_Notcalled; do
  for pos in -1 -2; do
    "$PY" extract_hidden_states.py --model "$MODEL" --dataset "data/smoke/formatted-$c-Qwen3-0.6B.json" \
      --layers "$LAYERS" --position "$pos" --output_dir clusters --batch_size 4 2>&1 | grep -E "Shape|complete|Error|error" | tail -2
  done
done
"$PY" probe.py --model Qwen3-0.6B --data_name smoke --classification_type necessity --use_pos_weight 2>&1 | tail -4
"$PY" probe.py --model Qwen3-0.6B --data_name smoke --classification_type action --use_pos_weight 2>&1 | tail -4
ls probe_weights_necessity/Qwen3-0.6B/smoke | wc -l
ls probe_results_necessity_log/Qwen3-0.6B/smoke
