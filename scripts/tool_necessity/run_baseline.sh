#!/usr/bin/env bash
# GPU baseline for tool-necessity (Fig 3/4): NOT YET RUN. Plan in reports/tool-necessity.md.
# One model per invocation, both domains. Uses the released labels and tool-call splits (raw_data/),
# so no generation is needed. Steps:
#   1. format_input.py (upstream, unchanged) for the 4 clusters x 2 domains
#   2. extract_all.py: upstream extract_hidden_states_batched() for all layers x K=-1..-20
#      (bit-identical to the upstream CLI on the smoke test)
#   3. eval_released_probes.py: authors' released .npz probes on our features, upstream split + MCC
#   4. probe.py (upstream, unchanged), with and without --use_pos_weight, 3 repeats (init is unseeded)
#
# Usage on the GPU machine, from the project root with the vendored checkout at external/tool-necessity:
#   bash scripts/tool_necessity/run_baseline.sh Qwen/Qwen3-8B b968826d9c46dd6066d109eabc6255188de91218 /workspace/tn
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
MODEL="${1:?hf model id}"; REV="${2:?model revision sha}"; WORK="${3:?work dir}"
BASE="${MODEL##*/}"
S="$ROOT/scripts/tool_necessity"
mkdir -p "$WORK"; [ -d "$WORK/repo" ] || cp -R "$ROOT/external/tool-necessity" "$WORK/repo"
cd "$WORK/repo"
mkdir -p released && mv -n probe_weights_necessity probe_weights_action released/ 2>/dev/null || true

# Environment: root requirements.txt is unpinned (torch>=2.0, transformers>=4.30); pin to the vLLM 0.8.5 era.
# pip install "torch==2.6.0" "transformers==4.51.3" "accelerate==1.6.0" jinja2 "numpy<2.3"
python -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.get_device_name())"

for DS in truthfulqa math_arithmetic_union; do
  for c in necessary_called necessary_Notcalled unnecessary_called unnecessary_Notcalled; do
    python format_input.py --raw_data "raw_data/$DS/$BASE/$c.json" --model "$MODEL" --output_dir "data/$DS"
  done
  python "$S/extract_all.py" --model "$MODEL" --revision "$REV" --data_name "$DS" --positions 20 --batch_size 8
  for KIND in necessity action; do
    python "$S/eval_released_probes.py" --model "$BASE" --data_name "$DS" --kind "$KIND" \
      --weights_dir "released/probe_weights_$KIND" --out "$WORK/released_${KIND}_${BASE}_${DS}.csv"
  done
done

# Independent probe fits with the upstream script. probe.py reads ./clusters and writes
# probe_weights_<kind>/ and probe_results_<kind>_log/; keep each repeat in its own folder.
for REP in 1 2 3; do
  for PW in pos_weight unweighted; do
    FLAG=""; [ "$PW" = pos_weight ] && FLAG="--use_pos_weight"
    for DS in truthfulqa math_arithmetic_union; do
      for KIND in necessity action; do
        python probe.py --model "$BASE" --data_name "$DS" --classification_type "$KIND" $FLAG > /dev/null
      done
    done
    OUTD="$WORK/refit/${PW}/rep${REP}"; mkdir -p "$OUTD"
    mv probe_weights_necessity probe_weights_action probe_results_necessity_log probe_results_action_log "$OUTD/"
  done
done
echo "done: $WORK"
