"""Tokenization checks for extract_hidden_states.py (tokenizer files only, no model weights).

For each of the paper's four models: padding side, pad token, and whether tokenizer(query) on the
repo's rendered prompt (which already starts with the BOS text for Llama) adds a second BOS.
Also checks, for Qwen3-0.6B on the smoke subset, that batched extraction (batch 4) equals
unbatched extraction, i.e. that the K-index arithmetic is right under the tokenizer's padding.

Usage (smoke venv): <venv>/bin/python scripts/tool_necessity/check_tokenization.py <smoke_repo_copy>
"""

import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
repo = Path(sys.argv[1])
sys.path.insert(0, str(repo))
for cand in [ROOT / ".env.local", ROOT.parents[2] / ".env.local"]:
    if cand.exists():
        for line in cand.read_text().splitlines():
            if line.startswith("HF_TOKEN="):
                os.environ.setdefault("HF_TOKEN", line.split("=", 1)[1].strip().strip('"'))
        break

from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from extract_hidden_states import extract_hidden_states_batched  # noqa: E402
from position_spec import PositionSpec  # noqa: E402

sys.path.insert(0, str(repo / "Inference"))
from eval_from_local import get_handler  # noqa: E402
from inference.model_map import MODEL_TO_HANDLER  # noqa: E402

rec = json.load(open(ROOT / "external/tool-necessity/raw_data/truthfulqa/Llama-3.1-8B-Instruct/necessary_called.json"))[0]
for mid in ["Qwen/Qwen3-8B", "Qwen/Qwen3-4B", "meta-llama/Llama-3.1-8B-Instruct", "meta-llama/Llama-3.2-3B-Instruct"]:
    tok = AutoTokenizer.from_pretrained(mid)
    handler = get_handler(MODEL_TO_HANDLER[mid], model_path=mid, load_model=False)
    q = handler.format_input(rec["history"], tools=rec["function"], use_time_stamp=False)
    ids = tok(q)["input_ids"]
    bos = tok.bos_token_id
    n_bos = sum(1 for i in ids[:3] if bos is not None and i == bos)
    print(f"{mid:34s} padding_side={tok.padding_side} pad={tok.pad_token!r} eos={tok.eos_token!r} "
          f"bos={tok.bos_token!r} leading_bos_count={n_bos} n_tokens={len(ids)} last5={tok.convert_ids_to_tokens(ids[-5:])}")

# batch invariance with the authors' extraction function
mid = "Qwen/Qwen3-0.6B"
tok = AutoTokenizer.from_pretrained(mid)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.float16, low_cpu_mem_usage=True).eval()
queries = [r["query"] for r in json.load(open(repo / "data/smoke/formatted-necessary_called-Qwen3-0.6B.json"))]
lens = [len(tok(q)["input_ids"]) for q in queries]
spec = PositionSpec.from_cli_args("-1")
a = extract_hidden_states_batched(queries, model, tok, [14, 28], spec, 4, "cpu")
b = extract_hidden_states_batched(queries, model, tok, [14, 28], spec, 1, "cpu")
for L in (14, 28):
    rel = ((a[L].float() - b[L].float()).norm(dim=1) / b[L].float().norm(dim=1)).max().item()
    print(f"Qwen3-0.6B layer {L}: max relative diff batch4 vs batch1 = {rel:.2e}; prompt lengths {min(lens)}-{max(lens)}")
