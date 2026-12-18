#!/usr/bin/env bash
# Build the two Python environments for the Emergent Response Planning replication.
#   venv-base: the authors' declared stack (requirements.txt pins + their optional
#              vllm==0.6.1.post1, which brings torch 2.4.0) for Llama-3 and Qwen2.
#   venv-ext : a current stack for Qwen3 and Gemma 4, which transformers 4.46.3 cannot load
#              (vllm 0.34.0 / transformers 5.22.2, the versions used for Gemma 4 in the
#              Truthfulness Spectrum run).
set -euo pipefail
ERP_ROOT=${ERP_ROOT:-/root/erp}
export PATH="$HOME/.local/bin:$PATH"
cd "$ERP_ROOT"
REQ=upstream/requirements.txt

if [ ! -x venv-base/bin/python ]; then
  uv venv -q -p 3.10 venv-base
  VIRTUAL_ENV=$ERP_ROOT/venv-base uv pip install -q "vllm==0.6.1.post1" -r $REQ hf_transfer
fi

if [ ! -x venv-ext/bin/python ]; then
  uv venv -q -p 3.12 venv-ext
  # Upstream pins that conflict with vllm 0.34 / transformers 5 are left to the resolver
  # (torch, transformers, numpy, accelerate, peft, datasets); the rest stay pinned.
  grep -v -E '^(transformers|numpy|accelerate|peft|datasets|torch)' $REQ > /tmp/req_ext.txt
  VIRTUAL_ENV=$ERP_ROOT/venv-ext uv pip install -q "vllm==0.34.0" "transformers==5.22.2" datasets accelerate peft -r /tmp/req_ext.txt hf_transfer
fi

for v in base ext; do
  venv-$v/bin/python -m pip --version >/dev/null 2>&1 || true
  VIRTUAL_ENV=$ERP_ROOT/venv-$v uv pip freeze > "$ERP_ROOT/pip_freeze_$v.txt"
  venv-$v/bin/python -c "import torch, transformers, vllm, datasets; print('$v', torch.__version__, transformers.__version__, vllm.__version__, datasets.__version__, torch.cuda.is_available())"
done
