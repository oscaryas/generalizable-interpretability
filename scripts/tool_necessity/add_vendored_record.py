"""Append the tool-necessity record to data/vendored_repos.json (once) and check no other record changed.

Usage: python3 scripts/tool_necessity/add_vendored_record.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "data" / "vendored_repos.json"
RECORD = {
    "title": "Model-Adaptive Tool Necessity Reveals the Knowing-Doing Gap in LLM Tool Use",
    "rank": None,
    "focus": "probing",
    "url": "https://github.com/chengez/Tool-Cognition-Action.git",
    "slug": "tool-necessity",
    "status": "vendored",
    "commit": "d521b3b0f86c12b10248a81c3d47cd79f85515c1",
}

before = json.loads(P.read_text())
if any(r["slug"] == RECORD["slug"] for r in before["repos"]):
    print("record already present")
else:
    after = json.loads(P.read_text())
    after["repos"].append(RECORD)
    P.write_text(json.dumps(after, indent=2, ensure_ascii=False) + "\n")
    check = json.loads(P.read_text())
    assert check["repos"][:-1] == before["repos"], "other records changed"
    assert {k: v for k, v in check.items() if k != "repos"} == {k: v for k, v in before.items() if k != "repos"}
    assert check["repos"][-1]["commit"] and len(check["repos"][-1]["commit"]) == 40
    print("appended; other", len(before["repos"]), "records unchanged")
