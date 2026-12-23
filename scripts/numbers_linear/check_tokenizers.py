"""Check whether a tokenizer satisfies upstream get_embeds.py's position finder (exactly 5 special positions).

Upstream marks a token as a digit when `tokens[i] in '0123456789'` (a substring test), so it only works for
tokenizers that emit one token per digit (or, by accident, ascending runs like '123'). Run on the first
200 prompts of raw.jsonl per digit count.

Usage: python check_tokenizers.py <raw.jsonl> <model_id>[@revision] ...
"""
import json
import sys
from collections import Counter

from transformers import AutoTokenizer

TEMPLATE = 'Question: What is the sum of {a} and {b} ?\nAnswer: '
rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
sample = [r for r in rows if r["split"] == "train"][::20]

for spec in sys.argv[2:]:
    mid, _, rev = spec.partition("@")
    tok = AutoTokenizer.from_pretrained(mid, revision=rev or None)
    ok, bad = 0, Counter()
    example = None
    for r in sample:
        prompt = TEMPLATE.format(a=r["a"], b=r["b"])
        tokens = tok.convert_ids_to_tokens(tok(prompt)["input_ids"])
        sp = []
        for i in range(len(tokens) - 1):
            if tokens[i] in '0123456789' and (i == 0 or tokens[i - 1] not in '0123456789'):
                sp.append(i)
            if tokens[i] in '0123456789' and tokens[i + 1] not in '0123456789':
                sp.append(i)
        sp.append(len(tokens) - 1)
        if len(sp) == 5:
            ok += 1
            if example is None:
                example = (tokens, sp)
        else:
            bad[r["num_digits"]] += 1
    print(f"{spec}: {ok}/{len(sample)} prompts pass; failures by digit count {dict(bad)}")
    if example:
        t, sp = example
        print("   tokens:", t)
        print("   special positions:", sp, "| key positions n1..n2start, n2..last:",
              [t[i] for i in list(range(sp[1], sp[2])) + list(range(sp[3], sp[4] + 1))])
