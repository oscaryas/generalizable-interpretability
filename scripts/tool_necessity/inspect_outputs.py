"""Check what the released *_outputs.json files hold: tool-mode greedy outputs or no-tool samples.

For each model/domain, compares whether each released output contains the model's
tool-call pattern (Inference/inference/model_map.py) with the record's called/Notcalled split.

Usage: python3 scripts/tool_necessity/inspect_outputs.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "external" / "tool-necessity" / "raw_data"
PAT = {"Qwen3-8B": ["<tool_call>", "</tool_call>"], "Qwen3-4B": ["<tool_call>", "</tool_call>"],
       "Llama-3.1-8B-Instruct": ['"name"', '"parameters"'], "Llama-3.2-3B-Instruct": ['"name"', '"parameters"']}

for ds in ["math_arithmetic_union", "truthfulqa"]:
    for model, pats in PAT.items():
        base = RAW / ds / model
        called = {}
        for c in ["necessary_called", "necessary_Notcalled", "unnecessary_called", "unnecessary_Notcalled"]:
            for r in json.load(open(base / f"{c}.json")):
                called[r["id"]] = c.endswith("_called")
        agree = n = has_call = 0
        for nec in ["necessary", "unnecessary"]:
            outs = json.load(open(base / f"{nec}_{model}_outputs.json"))
            for o in outs:
                is_call = all(p in o["output"] for p in pats)
                has_call += is_call
                agree += is_call == called[o["id"]]
                n += 1
        print(f"{ds:22s} {model:22s} outputs={n} with_call_pattern={has_call} agree_with_split={agree}/{n}")
        if ds == "math_arithmetic_union" and model == "Qwen3-8B":
            outs = json.load(open(base / f"necessary_{model}_outputs.json"))
            for o in outs[:3]:
                print("   example:", o["id"], repr(o["output"][:200]))
