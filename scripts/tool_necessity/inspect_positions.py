"""Which tokens sit at each position K for a model/domain's probing prompts (no model weights).

Usage (smoke venv): <venv>/bin/python scripts/tool_necessity/inspect_positions.py <repo_copy> Qwen/Qwen3-8B truthfulqa
"""

import collections
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
repo, mid, ds = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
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

tok = AutoTokenizer.from_pretrained(mid)
h = get_handler(MODEL_TO_HANDLER[mid], model_path=mid, load_model=False)
raw = ROOT / "external/tool-necessity/raw_data" / ds / mid.split("/")[-1]
recs = [r for c in ["necessary_called", "necessary_Notcalled", "unnecessary_called", "unnecessary_Notcalled"]
        for r in json.load(open(raw / f"{c}.json"))]
ids_all = [tok(h.format_input(r["history"], tools=r["function"], use_time_stamp=False))["input_ids"] for r in recs]
print(repr(tok.decode(ids_all[0][-25:])))
for K in range(-20, 0):
    c = collections.Counter(tok.convert_ids_to_tokens(ids[K]) for ids in ids_all)
    print(K, "distinct", len(c), c.most_common(3))
