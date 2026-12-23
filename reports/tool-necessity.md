# Model-Adaptive Tool Necessity Reveals the Knowing-Doing Gap in LLM Tool Use

> **Status (23 Dec 2026): baseline run done. Verdict: Partial.** The Fig 3/4 baseline ran on one RTX 4090 (Vast.ai) on 22–23 Dec 2026 and took about 1 h 45 min, about $1.05. The cross-model extension has not been run.

## Sources

| Field | Value |
| :--- | :--- |
| Paper | [arXiv 2605.14038](https://arxiv.org/abs/2605.14038) (NeurIPS 2026). Cheng, Fan, JafariRaviz, Rezaei, Feizi |
| Code | [chengez/Tool-Cognition-Action](https://github.com/chengez/Tool-Cognition-Action) |
| Commit | `d521b3b0f86c12b10248a81c3d47cd79f85515c1`, used for every run. It was cloned and checked out on the GPU machine. It was HEAD on 22 Dec 2026 (last push 24 Sep 2026). No tags or releases |
| License | None stated. The repo has no LICENSE file and the GitHub API returns `license: null`. We run the code but do not redistribute it. The HF dataset card declares MIT for the data |
| Data / labels | `raw_data/` in the repo, also mirrored at [yizecheng/model-adaptive-tool-necessity](https://huggingface.co/datasets/yizecheng/model-adaptive-tool-necessity) @ `cc92815d77444dee391bdd2709d2935c72ffdfb6`. All 65 JSON files are byte-identical to the mirror (git blob ids). SHA-256 per file: `data/results/tool-necessity/release_sha256.csv` |
| Released probes | `probe_weights_necessity/`, `probe_weights_action/`: 2 × 5,280 `.npz` files. Aggregate SHA-256 `cd8f2254…e470c6` / `4eba3091…307607` (definition in `release_sha256.csv`) |
| Models | Qwen/Qwen3-8B, Qwen/Qwen3-4B, meta-llama/Llama-3.1-8B-Instruct, meta-llama/Llama-3.2-3B-Instruct. The authors pin no revisions. We used HF `main` as of 22 Dec 2026: `b968826d9c46dd6066d109eabc6255188de91218`, `1cfa9a7208912126459214e8b04321603b3df60c`, `0e9e39f249a16976918f6564b8830bc894c89659`, `0cb88a4f764b7a12671c53f0838cd831a0843b95` |
| Activation cache | Public: `hf://buckets/JinesisAutoInterp/generalizable-interpretability/tool-necessity/baseline/{qwen3-8b,qwen3-4b,llama-3.1-8b-instruct,llama-3.2-3b-instruct}/public/`, 31,920 files, all verified after upload (a repeat `--dry-run` sync reported every file as identical). Contents: `cache/{arithmetic,truthfulqa}__K<k>/layer_XX.npy` with a `.json` sidecar for every layer and K = −1..−20, plus `index.npz` (row ids, cluster, necessity and action labels; row order N-C, N-NC, UN-C, UN-NC); `probes/refit-posweight-rep1-{necessity,action}/<dataset>/L<ll>_K<k>.pth`, our refits as `nn.Linear(d, 1)` state dicts with sidecars. We downloaded one slice back (llama-3.1-8b-instruct `truthfulqa__K-5`); it loads and scores correctly |
| Run entry points | Upstream `format_input.py` and `probe.py`, unchanged. Features: upstream `extract_hidden_states_batched()` through `scripts/tool_necessity/extract_all.py`. Qwen3-8B TruthfulQA used the upstream function itself; everything else used its `--one_pass` mode, which was bit-identical to the upstream output on all 2,880 Qwen3-8B TruthfulQA files on the GPU and on all 224 smoke-test files. Released-probe scoring: `eval_released_probes.py`. Comparison: `compare_targets.py`. GPU driver: notebook `remote-kernels/20261222-223422_tn_bda9d3b0_86d12c38.ipynb` in the main checkout |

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
| Fig 5 (cosine) | Computable from released weights alone (`released_probe_cosine.csv`). The paper figure matches those cosines exactly (`fig5_cosine_check.csv`, see Replication) |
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
3. **Probe fitting.** Weight decay 0.01, 100 full-batch epochs and `--use_pos_weight` (README command) are not in the paper; the paper's Eq. 3 is unweighted BCE. The GPU run indicates that the released weights were fit with `--use_pos_weight` (see Replication).
4. **Prompt tokenisation at extraction.**
   - The repo's Jinja templates already emit `<|begin_of_text|>`, and `extract_hidden_states.py` tokenises with `add_special_tokens=True`, so Llama prompts start with **two BOS tokens**. Qwen has no BOS.
   - Qwen3 prompts end with an empty `<think>\n\n</think>\n\n` block (thinking disabled), so K = −1..−5 are template tokens, not query text.
   - Extraction runs in fp16, not bf16.
   - Padding is right-sided for all four tokenizers, so the `seq_len + K` index is correct. Checked in `scripts/tool_necessity/check_tokenization.py`.
5. **Call detection for Llama-3.2-3B.** The repo's `MODEL_TO_TOOLCALL_SIGNATURE` (`"name"` AND `"parameters"`) reproduces only 2,891/4,000 and 791/817 of the released splits. The model emits `{"function": …, "parameters": …}`. The rule `"parameters"` alone reproduces 100%. The script that actually produced the splits is not released.
6. **Unused bug.** `SimpleLinearProbe.predict` applies the 0.5 threshold to raw logits instead of sigmoid outputs. The reported metrics use the correct path (sigmoid > 0.5), so the bug does not affect the targets.
7. **Table 2 split.** Llama-3.1-8B TruthfulQA "before" (28.66%) does not match the seed-42 split; see the target table above.
8. **Released far-position probes vs Fig 3/4** (found in the GPU run). For K ≤ −14 the released `.npz` probes do not reproduce Fig 3/4 on our features, although Fig 5 is computed from them; see Replication.
9. **Fig 5 text vs figure.** §5.3 says the Qwen3-4B cosine collapses at the last token and late layers. The paper's own Fig 5 shows about 0.5 there (Arithmetic).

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

On CPU the released probes for the paper's models were only shape-checked; they were scored on real features in the GPU run (Replication).

## Replication

### How the baseline was run (22–23 Dec 2026)

**Machine.** One RTX 4090 (24 GB) on Vast.ai, offer 61199040 at $0.61/h. It ran about 1 h 45 min, about $1.05 in total, and was terminated after the uploads were verified.

**Environment.** Python 3.11 with torch 2.6.0+cu124, transformers 4.51.3, accelerate 1.6.0 and numpy < 2.3.

**Extraction.**
- Uses the authors' own path: fp16, `device_map="auto"` (the whole model on the one GPU), batch size 8, right padding, `output_hidden_states`, the released prompts, and the upstream `format_input.py` templates.
- No bf16: the authors' code hard-codes fp16, and the released probes were fit on fp16 features.
- Every layer 1..L at K = −1..−20, for all four models × both domains, 4,817 prompts per model. No text is generated.

**Probes.**
- *(a) Released-checkpoint scoring.* The authors' `.npz` probes, applied to our features on the reconstructed seed-42 test split. 1,200 test rows for Arithmetic, 246 for TruthfulQA.
- *(b) Independent refit.* Upstream `probe.py`, unchanged, with `--use_pos_weight`.
  - One repeat for every panel.
  - Qwen3-8B TruthfulQA also got two more pos_weight repeats and one unweighted run.
  - Initialisation is unseeded, but the spread across repeats is small: median per-cell SD 0.014 (necessity) and 0.012 (action), with rare unstable fits of up to 0.4–0.6 MCC.
- **Which loss.** `--use_pos_weight` matches the released weights better than the unweighted loss. On Qwen3-8B TruthfulQA necessity at K = −1..−13, mean cos(refit, released) is 0.93–0.97 with pos_weight against 0.91–0.96 unweighted. A local CPU refit of Llama-3.1-8B TruthfulQA at K = −5 (`refit_from_bucket.py`) gives pos_weight MCC within about 0.05 of the released probes, while unweighted is 0.1–0.25 lower. So the released probes were most likely fit as in the README command, not with the paper's unweighted Eq. 3.

**How we compared.** Every Fig 3/4 cell, 10,560 in all, against the digitised targets (±0.03 MCC from the colour bar). Files: `data/results/tool-necessity/fig34_replication.csv` (long format; paper, replication, delta, source) and `fig34_summary.csv` (split by region). Raw run outputs: `data/results/tool-necessity/run/`.

### Results

Mean |Δ| MCC against the paper. "Near" means K = −10..−1 (the generation template plus the last query tokens); "all" means all 20 positions.

| Panel | Released probes on our features: near / all | Our refit (`probe.py`, pos_weight): near / all |
| :--- | ---: | ---: |
| Necessity · Qwen3-8B · Arithmetic | 0.015 / 0.019 | 0.054 / 0.047 |
| Necessity · Qwen3-8B · TruthfulQA | 0.007 / 0.072 | 0.022 / 0.044 |
| Necessity · Qwen3-4B · Arithmetic | 0.023 / 0.028 | 0.033 / 0.034 |
| Necessity · Qwen3-4B · TruthfulQA | 0.007 / 0.107 | 0.025 / 0.040 |
| Necessity · Llama-3.1-8B · Arithmetic | 0.040 / 0.065 | 0.041 / 0.056 |
| Necessity · Llama-3.1-8B · TruthfulQA | 0.108 / 0.150 | 0.076 / 0.089 |
| Necessity · Llama-3.2-3B · Arithmetic | 0.057 / 0.072 | 0.057 / 0.058 |
| Necessity · Llama-3.2-3B · TruthfulQA | 0.013 / 0.092 | 0.017 / 0.091 |
| Action · Qwen3-8B · Arithmetic | 0.058 / 0.049 | 0.062 / 0.056 |
| Action · Qwen3-8B · TruthfulQA | 0.046 / 0.083 | 0.050 / 0.053 |
| Action · Qwen3-4B · Arithmetic | 0.019 / 0.017 | 0.033 / 0.030 |
| Action · Qwen3-4B · TruthfulQA | 0.028 / 0.090 | 0.034 / 0.043 |
| Action · Llama-3.1-8B · Arithmetic | 0.107 / 0.126 | 0.107 / 0.110 |
| Action · Llama-3.1-8B · TruthfulQA | 0.096 / 0.131 | 0.036 / 0.044 |
| Action · Llama-3.2-3B · Arithmetic | 0.049 / 0.094 | 0.049 / 0.160 |
| Action · Llama-3.2-3B · TruthfulQA | 0.020 / 0.105 | 0.024 / 0.059 |
| **All 10,560 cells** | **0.043 / 0.080** (65% / 54% within 0.05) | **0.045 / 0.061** (62% / 58% within 0.05) |

![Paper vs replication](../figures/tool-necessity/paper_vs_replication.png)

*Layer-mean MCC at each token position. The shaded band is K = −20..−11.*

### What the results show

**Feature parity holds near the end of the prompt.**
- At K = −10..−1, the authors' released probes score our features to within the digitisation error in 7 of 8 Qwen panels and in Llama-3.2-3B TruthfulQA (mean |Δ| 0.007–0.028).
- In those panels our refits also match the released weights in direction: cosine about 0.93–0.99.
- So the authors' extraction (fp16, double BOS for Llama, Jinja templates) is reproduced by their released code.

**Part of the remaining near-region gap comes from digitisation.**
- The bias depends on the value, which points to the colour bar. Below an MCC of about 0.5 it is about 0. Above 0.6 it is −0.06 to −0.08 on the necessity colour bar and +0.06 to +0.11 on the action bar (released-probe cells binned by our value).
- Llama-3.1-8B Arithmetic action is the extreme case. It is 0.94–0.96 everywhere in our run, which is above the bar's 0.75 top tick. The digitised panel reads a flat 0.84, which looks like colour-bar saturation rather than a real gap: refit and released probes agree on our features.
- Llama-3.1-8B TruthfulQA necessity is the one near-region panel where released and refit disagree with each other (released 0.42–0.47, refit 0.25–0.34). The paper's values lie in between.

**Far positions (K ≤ −11, and in practice K ≤ −14) do not reproduce consistently, and the released artifacts disagree with each other there.**
- In the TruthfulQA panels, the released probes score far higher on our features than the paper shows. Qwen3-8B necessity at K = −15/−16: 0.64 against 0.28 in the paper. Our refit is about 0.27, close to the paper.
- Below K ≈ −13, the cosine between refit and released weights falls from about 0.95 to about 0.6.
- At these positions the released probes are 86% accurate on all 817 rows, and no alternative split seed makes them look held-out. So they are not scoring higher because they were fit on a different split; they simply separate the labels better.
- In Llama-3.2-3B Arithmetic action, the released probes reproduce the paper's collapse to about 0 at K ≤ −16, while our refit stays at 0.57 at every far position.
- **So for K ≤ −14 the released `.npz` files are not consistently the probes behind Fig 3/4.** Their cosines do reproduce Fig 5 (next section). Which run produced which artifact cannot be settled from the release.

**The qualitative claims reproduce.** Share of cells with MCC ≥ 0.4, necessity, paper vs our refit:

| Model | Arithmetic: paper → refit | TruthfulQA: paper → refit |
| :--- | :--- | :--- |
| Qwen3-8B | 60 → 57% | 20 → 15% |
| Qwen3-4B | 81 → 82% | 16 → 14% |
| Llama-3.1-8B | 69 → 46% | 25 → 10% |
| Llama-3.2-3B | 76 → 61% | 50 → 28% |

- Necessity is linearly decodable on Arithmetic and much less on TruthfulQA. Same-family heatmaps look alike.
- The action probe reaches MCC ≥ 0.4 over broad regions: 37–100% of cells in our refits, against 39–100% in the paper.
- The Llama necessity panels come out weaker than the paper in our refits: 15–24 points fewer cells above 0.4.

### Fig 5: the Qwen3-4B cosine of 0.51

`scripts/tool_necessity/digitize_cosine.py` digitises the paper's Fig 5 the same way as Fig 3/4 and compares it with cos(w_c, w_a) from the released weights.
- All 8 panels match: correlation ≥ 0.998 and mean |Δ| ≤ 0.010 (`fig5_cosine_check.csv`). Fig 5 was computed from exactly these released weights.
- At K = −1, layers 33–36, the paper's own figure shows 0.49 / 0.45 / 0.45 / 0.52 for Qwen3-4B Arithmetic, against 0.49 / 0.45 / 0.44 / 0.51 from the weights. Qwen3-8B Arithmetic is about 0.2, and every TruthfulQA and Llama panel is 0.0–0.14.

**So the 0.51 does not contradict the paper's data. It contradicts the paper's text.**
- §5.3 says that for "Qwen3-8B and Qwen3-4B, the cosine similarity falls back to small values exactly in the bottom right corner".
- In the authors' own figure and weights, Qwen3-4B Arithmetic falls from 0.7–0.8 (mid layers, K = −3..−8) to about 0.5 at the readout. That is a drop, not near-orthogonality.
- The near-orthogonality claim holds for 7 of 8 model × domain panels (cosine ≤ 0.22 at the readout) and fails for Qwen3-4B Arithmetic.

### Diagnostics on the released artifacts (from the release audit)

| Target | Comparison type | Result |
| :--- | :--- | :--- |
| Table 1 mismatch (8 cells) | Released-artifact diagnostic (re-reading released splits) | mean \|Δ\| 0.03 pp, max 0.06 pp |
| Table 2 "before" (4 cells) | Released-artifact diagnostic with the reconstructed split | 3 exact; Llama-3.1-8B TruthfulQA +2.64 pp |
| Table 2 "after" | Not run | Blocked: no probe-guided decoding code |

**Verdict: Partial.**
- *Recovered:* the Fig 3/4 probing claims, qualitatively; and feature-level parity with the authors at K = −10..−1, where the released probes on our features match the digitised Qwen panels and Llama-3.2-3B TruthfulQA within about 0.03 MCC.
- *Partly recovered:* the Llama panels. They carry deltas of 0.04–0.11, partly from colour-bar saturation, and our refits find fewer necessity cells above 0.4.
- *Not recovered:* far positions (K ≤ −14). There the released weights, the paper's Fig 3/4 and our refits are mutually inconsistent.
- *Not tested:* Table 2 (no code) and label regeneration (no code).
- *Comparability:* approximate (digitised raster, ±0.03 MCC). Code: released, unchanged. Labels: released, not regenerated.

## Remaining GPU work (not run)

- *Label regeneration* is an independent check of Table 1. It would need 192,680 tool-free samples at T = 0.7 plus 19,268 greedy tool-mode runs, about 55 M generated tokens: about 2 h on an H100 or L40S with vLLM 0.8.5, about $3–5. It needs reconstructed code: the sampling loop, an answer parser and a TruthfulQA grader. The grader is unspecified in the paper; if it was an LLM judge, add API cost.
- *Table 2* would need a reconstruction of probe-guided decoding: force or mask the tool-call token from the last-token, last-layer necessity probe. It costs about 2 × 1,446 greedy runs.
- *Unused plan script.* `scripts/tool_necessity/run_baseline.sh` is the pre-run plan. The run itself used `extract_all.py` (`--one_pass`), `eval_released_probes.py`, upstream `probe.py` and `restage_cache.py`, driven from the notebook listed in Sources.

## Cross-model Extension (planned, not run; the baseline is only Partial, so any run would be labelled near-region only)

**Panel.**

- Qwen2.5-7B-Instruct and Ministral-8B-Instruct-2410. Their tool-call handlers already exist in the repo, so prompt formatting stays on public code.
- Gemma-4-12B-it, for overlap with the emergent-response-planning and truthfulness-spectrum panels. It needs a new handler (private code).

**On-policy labels.** Necessity and action labels must be regenerated for each new model: 10 tool-free samples at T = 0.7 plus a greedy tool-mode run. This depends on the reconstructed generation and grading code described above, so labels and label balance will change with the model.

**Held fixed:** prompts, tool specs, the probe family and settings, the seed-42 70/30 split and the MCC metric. The system prompt is a free choice that changes action labels. Use the neutral Qwen/TruthfulQA prompt and the paper-majority arithmetic prompt for every new model, and say so in the results.

**Cost.** About 1 h of vLLM generation plus about 1.5 h of extraction per 7–12B model on a 24–48 GB GPU, about $1–2 per model.

**Selection.** Any best-cell (layer, K) summary is test-selected and therefore *exploratory*.
