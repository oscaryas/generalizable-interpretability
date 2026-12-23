# Model-Adaptive Tool Necessity Reveals the Knowing-Doing Gap in LLM Tool Use

> **Status (22 Dec 2026): draft. Release audit and CPU smoke test are done. The baseline (Fig 3/4) is waiting for a GPU run. No GPU has been rented.**

## Sources

| Field | Value |
| :--- | :--- |
| Paper | [arXiv 2605.14038](https://arxiv.org/abs/2605.14038) (NeurIPS 2026). Cheng, Fan, JafariRaviz, Rezaei, Feizi |
| Code | [chengez/Tool-Cognition-Action](https://github.com/chengez/Tool-Cognition-Action) |
| Commit | Not recorded: no baseline run yet. Inspected snapshot `d521b3b0f86c12b10248a81c3d47cd79f85515c1` (HEAD on 22 Dec 2026, last push 24 Sep 2026; no tags or releases). This snapshot is not yet confirmed as the commit run |
| License | None stated. The repo has no LICENSE file and the GitHub API returns `license: null`. We run the code but do not redistribute it. The HF dataset card declares MIT for the data |
| Data / labels | `raw_data/` in the repo, also mirrored at [yizecheng/model-adaptive-tool-necessity](https://huggingface.co/datasets/yizecheng/model-adaptive-tool-necessity) @ `cc92815d77444dee391bdd2709d2935c72ffdfb6`. All 65 JSON files are byte-identical to the mirror (git blob ids). SHA-256 per file: `data/results/tool-necessity/release_sha256.csv` |
| Released probes | `probe_weights_necessity/`, `probe_weights_action/`: 2 × 5,280 `.npz` files. Aggregate SHA-256 `cd8f2254…e470c6` / `4eba3091…307607` (definition in `release_sha256.csv`) |
| Models | Qwen/Qwen3-8B, Qwen/Qwen3-4B, meta-llama/Llama-3.1-8B-Instruct, meta-llama/Llama-3.2-3B-Instruct. The authors pin no revisions. We will use HF `main` as of 22 Dec 2026: `b968826d…`, `1cfa9a72…`, `0e9e39f2…`, `0cb88a4f…` (full SHAs in the run plan) |
| Activation cache | None yet. Planned: `hf://buckets/JinesisAutoInterp/generalizable-interpretability/tool-necessity/baseline/<model-key>/public/` |
| Run entry points | Upstream `format_input.py`, `extract_hidden_states.py` (through the wrapper `scripts/tool_necessity/extract_all.py`, which calls the upstream function unchanged) and `probe.py`. Released-probe scoring: `scripts/tool_necessity/eval_released_probes.py` |

Registry: `data/upstream_repos.csv`. Paper targets: `data/results/candidate-targets/tool-necessity_targets.csv` and `figures/candidate-targets/tool-necessity.png`.

The paper defines tool necessity per model. A query needs a tool for model *f* if *f* does not answer it correctly in every one of N = 10 tool-free samples at T = 0.7. The paper then records whether the model calls a tool under greedy decoding with a calculator or search tool available. It reports a 26.5–54.0% mismatch between necessity and action (Table 1). Linear probes on the residual stream decode necessity, the "cognition" (Fig 3), and action (Fig 4). The paper argues that the two directions become nearly orthogonal at the last token and late layers (Fig 5). It calls this the knowing–doing gap. A probe-guided decoding fix cuts the misaligned rate by 35–77% (Table 2).

## Evaluation Protocol

| Item | Paper |
| :--- | :--- |
| Venue | NeurIPS 2026 |
| Models | Qwen3-8B, Qwen3-4B (thinking disabled), Llama-3.1-8B-Instruct, Llama-3.2-3B-Instruct |
| Data | Arithmetic: 4,000 synthetic expressions in 13 families. TruthfulQA: 817 questions |
| Necessity label | Necessary if not correct in all 10 no-tool runs at T = 0.7 (see the code-vs-paper findings: the released labels use ≥ 9 of 10) |
| Action label | Tool call or no tool call under greedy decoding (T = 0), using the model's native tool syntax and a per-model/domain system prompt |
| Probe | `nn.Linear(d, 1)`, BCE-with-logits, Adam lr 0.01. The code adds weight_decay 0.01, 100 full-batch epochs, and optional `pos_weight` (used in the README command) |
| Features | `output_hidden_states[l]` for l = 1..L at the last 20 prompt tokens (K = −1..−20), fp16, raw (no normalisation) |
| Evaluation | One 70/30 split, `np.random.seed(42)` permutation, test MCC at sigmoid > 0.5 |
| Primary target | Fig 3 necessity-probe MCC and Fig 4 action-probe MCC heatmaps: 4 models × 2 domains × L × 20 cells. Digitised from the raster through its colour bar, about ±0.03 MCC |
| Secondary | Table 1 mismatch rates (exact). Table 2 probe-guided decoding (exact) |

## Release Audit

### What is released

- **Labels and tool-call behaviour.** For every model × domain, `raw_data/` has the four clusters N-C, N-NC, UN-C and UN-NC. Each record holds the probing prompt (system prompt, user message, tool spec) and `metadata.correct_count/total_samples` from the 10 no-tool runs. `*_all.json` holds the same items with the no-tool system prompt. `*_{model}_outputs.json` holds the greedy tool-mode output for every item. Every tool-call outputs file reproduces the called/not-called split exactly, using the model_map signature for three models and `"parameters"` for Llama-3.2-3B (`scripts/tool_necessity/inspect_outputs.py`). **The expensive generation step therefore does not need to be rerun for Fig 3, Fig 4 or Table 1.**
- **Probe weights.** The full grid for all 4 models × 2 domains × 2 probes × L layers × 20 positions (10,560 files). Every file holds `weights` (1, hidden) float32 and `bias` (1,). Hidden sizes match the HF configs: 4096, 2560, 4096, 3072. Layers run 1..L with L = 36/36/32/28. Inventory: `data/results/tool-necessity/released_probe_inventory.csv`.
- **Not released:**
  - activations;
  - per-cell MCC logs or result files;
  - the 10 no-tool samples per prompt (only their correct counts);
  - the arithmetic generator (only `math_arithmetic.json`);
  - plotting code.

### What is missing per target

| Target | Status |
| :--- | :--- |
| Fig 3 / Fig 4 MCC | Runnable. The released prompts and labels feed `format_input.py` → `extract_hidden_states.py` → `probe.py`. Only a GPU is needed for extraction |
| Table 1 | Reproducible from the released splits, as a released-artifact diagnostic. All 8 mismatch rates match to the printed decimal: 41.65/31.09/26.55/41.86/38.48/30.84/53.98/32.80 vs 41.7/31.1/26.5/41.8/38.5/30.8/54.0/32.8. All 32 cell counts in the LaTeX table equal the released file sizes (`table1_released_split_check.csv`). Regenerating the labels is not possible with released code: there is no T = 0.7 sampling script, no correctness grader (none for TruthfulQA at all) and no splitting script |
| Fig 5 (cosine) | Computable from released weights alone (`released_probe_cosine.csv`). Not a transcribed target |
| Table 2 | **Blocked: no probe-guided decoding code.** The "before" rate on the reconstructed seed-42 test split matches 3 of 4 cells exactly: 41.58, 30.49, 37.83. Llama-3.1-8B TruthfulQA does not match: 31.30 vs 28.66. 28.66% is not k/246 for any integer k, so that cell used a different split or test-set size |

### Repository health check

| Check | Result | Evidence |
| :--- | :--- | :--- |
| Reachable and pinned | Pass | Public, not archived, 7 commits. HEAD `d521b3b0…` resolves. No tags |
| License | Fail | No LICENSE file; GitHub `license: null`. The HF dataset card says MIT (data only). We run the code but do not redistribute it |
| Paper-to-code map | Partial | Fig 3/4 → `format_input.py`, `extract_hidden_states.py`, `probe.py`. Table 1 → released splits only. Generation code is incomplete: `Inference/eval_from_local.py` is greedy tool-mode only and reads `sample['call_tool_output']['time']`, which no released record has, so it raises a KeyError on released data. No 10-sample T = 0.7 script, grader or splitter. No code for Table 2, Fig 5, the Sankey diagram or App. steering |
| Dependencies | Partial | Root `requirements.txt` is unpinned: `torch>=2.0.0`, `transformers>=4.30.0`, `accelerate>=0.20.0`. numpy, jinja2 and tqdm are undeclared. Today this resolves to torch 2.16.0 / transformers 5.27.1. `Inference/requirements.txt` pins `vllm==0.8.5.post1` (torch 2.6.0) and scikit-learn 1.7.2 but not transformers, which also resolves to 5.27.1 and is likely incompatible with vLLM 0.8.5. Not pinned and important: torch, transformers, numpy |
| Model revisions | Fail | HF ids only, no revisions. We record `main` SHAs |
| Data | Pass | Prompts, labels and splits present: 4,000 + 817 unique ids per model, no overlap between clusters. Mirrored on HF with identical bytes. SHA-256 recorded. TruthfulQA itself is public. The arithmetic generator is not released, but its output is |
| Released artifacts | Partial | Full probe-weight grid with correct shapes, plus labels and tool-call outputs. No activations, no MCC logs, no no-tool samples |
| Seeds and determinism | Partial | Split seed 42 is reproducible: our reconstruction gives Table 2 "before" exactly in 3 of 4 cells. Probe initialisation is unseeded (no `torch.manual_seed`). The T = 0.7 sampling seeds are unknown. The paper states no seeds |
| Code vs. paper | Fail | Discrepancies listed below. The largest is the necessity threshold (≥ 9 of 10 correct, against the paper's 10 of 10) |
| Known problems | Pass | 1 issue (#1, closed): a request to host the data on HF, since done. No reproduction or bug reports |
| Smoke test | Pass | The full format → extract → probe chain runs unchanged on CPU (details below) |

**Healthy enough to start: yes, for Fig 3/4 and Table 1.** The repo is reachable and pinned, Fig 3/4 maps to code, the data is downloadable, and the smoke test passes. Table 2 and any regeneration of labels are *Blocked* on unreleased code.

### Code vs. paper discrepancies

1. **Necessity threshold.**
   - Paper (§3.1 and the capability-boundary figure caption) and README: unnecessary means correct in all 10 runs.
   - Released data: every `unnecessary_*` record has `correct_count` ≥ 9, and every `necessary_*` record has ≤ 8. That is 0 violations of a "≥ 9 of 10" rule against 30–305 violations per cell of the stated rule.
   - Between 3.7 and 10.8 pp of each model's items with 9 of 10 correct are labelled unnecessary.
   - Table 1 and the appendix N/T sensitivity table (N = 10, T = 0.7 row, e.g. Qwen3-8B Arithmetic 14.4% = 578/4000) match the ≥ 9 labels. So the published numbers use ≥ 9, and only the text says 10/10. We keep the released labels for the baseline and flag this.
   - Under the stated rule, the necessity rate would rise, e.g. Llama-3.1-8B TruthfulQA from 27.9% to 38.1% (`released_split_counts.csv`).
2. **Undisclosed per-model, per-domain system prompts in tool mode.** There are four different prompts. Llama on TruthfulQA, all models on arithmetic, and Llama-3.2-3B in particular ("Do not call tools by default…") get prompts that discourage tool use. Qwen3 on TruthfulQA gets a neutral one. The paper says only "task-oriented prompts".
3. **Probe fitting.** Weight decay 0.01, 100 full-batch epochs and `--use_pos_weight` (README command) are not in the paper; the paper's Eq. 3 is unweighted BCE. Which setting produced the released weights is unknown. The GPU plan fits both and compares them with the released weights.
4. **Prompt tokenisation at extraction.**
   - The repo's Jinja templates already emit `<|begin_of_text|>`, and `extract_hidden_states.py` tokenises with `add_special_tokens=True`, so Llama prompts start with **two BOS tokens**. Qwen has no BOS.
   - Qwen3 prompts end with an empty `<think>\n\n</think>\n\n` block (thinking disabled), so K = −1..−5 are template tokens, not query text.
   - Extraction runs in fp16, not bf16.
   - Padding is right-sided for all four tokenizers, so the `seq_len + K` index is correct. Checked in `scripts/tool_necessity/check_tokenization.py`.
5. **Call detection for Llama-3.2-3B.** The repo's `MODEL_TO_TOOLCALL_SIGNATURE` (`"name"` AND `"parameters"`) reproduces only 2,891/4,000 and 791/817 of the released splits. The model emits `{"function": …, "parameters": …}`. The rule `"parameters"` alone reproduces 100%. The script that actually produced the splits is not released.
6. **Unused bug.** `SimpleLinearProbe.predict` applies the 0.5 threshold to raw logits instead of sigmoid outputs. The reported metrics use the correct path (sigmoid > 0.5), so the bug does not affect the targets.
7. **Table 2 split.** Llama-3.1-8B TruthfulQA "before" (28.66%) does not match the seed-42 split; see the target table above.

### Smoke test (CPU, 22 Dec 2026)

`scripts/tool_necessity/smoke_test.sh` setup:

- a copy of the pinned checkout, run unchanged;
- a clean Python 3.11 venv with torch 2.6.0, transformers 4.51.3, accelerate 1.6.0 and numpy 2.2.6;
- Qwen/Qwen3-0.6B, which is in the repo's model map;
- 8 records per cluster from `raw_data/truthfulqa/Qwen3-8B`;
- 28 layers × K ∈ {−1, −2}.

Results:

- `format_input.py`, then `extract_hidden_states.py`, then `probe.py` (necessity and action, `--use_pos_weight`) all ran end to end. They wrote 56 probes and the per-K logs.
- `extract_all.py`, which loads the model once and calls the upstream `extract_hidden_states_batched`, is bit-identical to the upstream CLI on all 224 tensors.
- `eval_released_probes.py`, which rebuilds the upstream split and MCC, reproduces probe.py's logged test MCC in 56 of 56 cells.
- Batch 4 vs batch 1 extraction differs by at most 2.4e-3 relative (fp16 numerics).

The released probes for the paper's models were only shape-checked. Their MCC needs features from the 3–8B models, which were not downloaded.

## Replication

Pending GPU. No Fig 3/4 values yet.

| Target | Comparison type | Result |
| :--- | :--- | :--- |
| Table 1 mismatch (8 cells) | Released-artifact diagnostic (re-reading released splits; not an independent rerun) | mean \|Δ\| 0.03 pp, max 0.06 pp (Qwen3-4B TruthfulQA 41.86 vs 41.8, rounding) |
| Table 2 "before" (4 cells) | Released-artifact diagnostic with the reconstructed split | 3 exact; Llama-3.1-8B TruthfulQA +2.64 pp |
| Fig 3 / Fig 4 | Planned: released probes on our features, plus our refits | pending |

**Verdict: pending.** Table 1 is consistent with the released artifacts, but that is a diagnostic, not a replication. Fig 3/4 and Table 2 are not yet tested. Table 2 is blocked by missing code.

## GPU Run Plan

**Approach.** Use the released labels and splits, so nothing needs to be generated, and re-extract features with the authors' code. Score the features two ways:

- **(a) Released-checkpoint compatibility.** Apply the authors' `.npz` probes to our features on the reconstructed seed-42 test split. This needs no fitting, and it checks feature parity directly.
- **(b) Independent refit.** Run the upstream `probe.py` with and without `--use_pos_weight`, 3 repeats, because initialisation is unseeded. Compare MCC with the digitised Fig 3/4 cells, and the weights' cosine with the released weights. The cosine tells us which loss the authors used.

**Commands.** On a Vast.ai machine via remote-kernels, one model per invocation:

```bash
pip install "torch==2.6.0" "transformers==4.51.3" "accelerate==1.6.0" jinja2 "numpy<2.3"
bash scripts/tool_necessity/run_baseline.sh Qwen/Qwen3-8B b968826d9c46dd6066d109eabc6255188de91218 /workspace/tn
bash scripts/tool_necessity/run_baseline.sh Qwen/Qwen3-4B 1cfa9a7208912126459214e8b04321603b3df60c /workspace/tn
bash scripts/tool_necessity/run_baseline.sh meta-llama/Llama-3.1-8B-Instruct 0e9e39f249a16976918f6564b8830bc894c89659 /workspace/tn
bash scripts/tool_necessity/run_baseline.sh meta-llama/Llama-3.2-3B-Instruct 0cb88a4f764b7a12671c53f0838cd831a0843b95 /workspace/tn
```

**Extraction budget.**

- Probing prompts average 300–312 tokens on Arithmetic and 255–272 on TruthfulQA (`prompt_lengths.py`), about 1.41 M tokens per model per position pass.
- The upstream function does one forward pass per position, so 20 passes give about 28 M prefill tokens per model and about 113 M in total.
- Cache size in fp16 (N × 20 × L × d × 2 B), with N = 4,817 prompts:

| Model | Cache (GB) |
| :--- | ---: |
| Qwen3-8B | 28.4 |
| Qwen3-4B | 17.8 |
| Llama-3.1-8B-Instruct | 25.3 |
| Llama-3.2-3B-Instruct | 16.6 |
| **Total** | **≈ 88** |

- Process one model at a time on a disk of at least 150 GB. Push each cache to the bucket before the next model. The cache will be restaged into the spec's per-layer layout (`cache/<dataset>__K<k>/layer_XX.npy` + `index.npz`). Probe fitting is negligible: 2 × 20 × L tiny full-batch fits per domain.

**Compute and cost.**

- At about 5k tokens/s HF-eager fp16 prefill for an 8B model on an RTX 4090, the estimate is about 1.5–2 h per 8B model and about 1 h each for the 4B and 3B models.
- Including overhead, about 5–7 GPU-h on one RTX 4090 (24 GB is enough for 8B fp16 at batch 8). Verified Vast offers on 22 Dec 2026 were $0.35–0.45/h.
- **Estimated cost: about $2–3 for the full four-model Fig 3/4 baseline.** An H100 would take about 2 h at about $2/h, so it is not cheaper.
- Optional speed-up: a single forward pass that gathers all 20 positions would cut compute about 20×. That counts as private code, so it should be used only after checking parity against the upstream path on a subset.

**Staged path.**

1. Qwen3-8B TruthfulQA (817 prompts; about 15–20 min on a 4090, under $0.25). Check the released-probe MCC against the Fig 3/4 cells first. This settles feature parity (fp16, double BOS, template) before spending more.
2. Qwen3-8B Arithmetic, then Llama-3.1-8B. These are also the two Table 2 models.
3. Qwen3-4B and Llama-3.2-3B.

Stop and diagnose if released-probe MCC on our features falls far below the digitised targets.

**Not in the baseline.**

- *Label regeneration* is an independent check of Table 1. It would need 4 × 4,817 × 10 = 192,680 tool-free samples at T = 0.7, plus 19,268 greedy tool-mode runs. Output lengths from the released greedy outputs are about 50–700 tokens; Qwen3 arithmetic averages 1.5–2.8 k characters and some outputs hit the 4,096-token cap. That totals about 55 M generated tokens, about 2 h on one H100 or L40S with vLLM 0.8.5, or about $3–5.
- Label regeneration needs reconstructed code: the sampling loop, an answer parser and a TruthfulQA grader. The paper does not say how TruthfulQA correctness was judged. If an LLM judge was used, about 33k judgments would cost API money. Treat this as reduced comparability. Optional.
- *Table 2* would need a reconstruction of probe-guided decoding: force or mask the tool-call token from the last-token, last-layer necessity probe. It costs about 2 × 1,446 greedy runs, which is negligible. Its comparability is reduced because the code is unreleased.

## Cross-model Extension (planned; runs only after the baseline is recovered)

**Panel.**

- Qwen2.5-7B-Instruct and Ministral-8B-Instruct-2410. Their tool-call handlers already exist in the repo, so prompt formatting stays on public code.
- Gemma-4-12B-it, for overlap with the emergent-response-planning and truthfulness-spectrum panels. It needs a new handler (private code).

**On-policy labels.** Necessity and action labels must be regenerated for each new model: 10 tool-free samples at T = 0.7 plus a greedy tool-mode run. This depends on the reconstructed generation and grading code described above, so labels and label balance will change with the model.

**Held fixed:** prompts, tool specs, the probe family and settings, the seed-42 70/30 split and the MCC metric. The system prompt is a free choice that changes action labels. Use the neutral Qwen/TruthfulQA prompt and the paper-majority arithmetic prompt for every new model, and say so in the results.

**Cost.** About 1 h of vLLM generation plus about 1.5 h of extraction per 7–12B model on a 24–48 GB GPU, about $1–2 per model.

**Selection.** Any best-cell (layer, K) summary is test-selected and therefore *exploratory*.
