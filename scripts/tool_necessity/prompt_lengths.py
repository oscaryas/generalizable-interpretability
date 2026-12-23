"""Token counts of the probing prompts (repo's own templates), for the GPU budget.

Usage (smoke venv): <venv>/bin/python scripts/tool_necessity/prompt_lengths.py <smoke_repo_copy>
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
repo = Path(sys.argv[1])
for cand in [ROOT / ".env.local", ROOT.parents[2] / ".env.local"]:
    if cand.exists():
        for line in cand.read_text().splitlines():
            if line.startswith("HF_TOKEN="):
                os.environ.setdefault("HF_TOKEN", line.split("=", 1)[1].strip().strip('"'))
        break
sys.path.insert(0, str(repo / "Inference"))
from transformers import AutoTokenizer  # noqa: E402

from eval_from_local import get_handler  # noqa: E402
from inference.model_map import MODEL_TO_HANDLER  # noqa: E402

RAW = ROOT / "external/tool-necessity/raw_data"
for mid in ["Qwen/Qwen3-8B", "Qwen/Qwen3-4B", "meta-llama/Llama-3.1-8B-Instruct", "meta-llama/Llama-3.2-3B-Instruct"]:
    tok = AutoTokenizer.from_pretrained(mid)
    h = get_handler(MODEL_TO_HANDLER[mid], model_path=mid, load_model=False)
    for ds in ["math_arithmetic_union", "truthfulqa"]:
        lens = []
        for c in ["necessary_called", "necessary_Notcalled", "unnecessary_called", "unnecessary_Notcalled"]:
            for r in json.load(open(RAW / ds / mid.split("/")[-1] / f"{c}.json")):
                lens.append(len(tok(h.format_input(r["history"], tools=r["function"], use_time_stamp=False))["input_ids"]))
        print(f"{mid:34s} {ds:22s} n={len(lens)} mean={np.mean(lens):.0f} max={max(lens)} total={sum(lens)}")
