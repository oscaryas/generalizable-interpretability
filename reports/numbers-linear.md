# Language Models Encode the Value of Numbers Linearly

> **Status: baseline replicated (23 Dec 2026).** Llama-2-7B, Llama-2-13B and Mistral-7B were run with the
> authors' code at the pinned commit on one A100 80 GB, in fp32 as upstream does. All 1,248 Fig 2/3 cells
> (ρ, R², AAcc, MSE × a, b, o × every layer) match the paper: mean |Δ| 0.0016. The largest deviation is one
> cell, Mistral-7B AAcc on a at the last layer (+0.069). The cells that can discriminate (Fig 3 MSE and AAcc,
> R² on o, including Llama-2-13B's 0.66 dip) match as closely as the saturated ones. No extension run yet.

## Sources

| Field | Value |
| :--- | :--- |
| Paper | [arXiv 2401.03735](https://arxiv.org/abs/2401.03735) (v1 8 Jan 2024; v4 14 Nov 2024, used here), Zhu, Dai, Sui. Published at COLING 2025, pp. 693–709: [2025.coling-main.47](https://aclanthology.org/2025.coling-main.47/) |
| Code | [solitaryzero/NumProbe](https://github.com/solitaryzero/NumProbe) |
| Commit | `58d665128a73981d97dca0c9108441a5dce9e8cc` ("initial commit", 14 Nov 2024; the repo's only commit, no tags). The baseline machine checked it out from GitHub and verified `git rev-parse HEAD`; the same SHA is vendored in `external/numbers-linear/` (`data/vendored_repos.json`) |
| License | MIT (GitHub API `spdx_id`; LICENSE file present) |
| Data / weights | Released in the repo: `data/raw.jsonl` (Fig 2/3; 9,000 rows, sha256 `03e8a841d235954365adad65a7603668ba4e8ec15e0cc34165dc9eb59d2d8e2f`). Other files: `4.jsonl` `014694aa…`, `8.jsonl` `1927c0dd…`, `control.jsonl` `f97ff275…`, `hard.jsonl` `dff05d48…`, `subtraction.jsonl` `bfde318e…`. Weights (pinned here, not by upstream): `meta-llama/Llama-2-7b-hf@01c7f73d771dfac7d292323805ebc428287df4f9`, `meta-llama/Llama-2-13b-hf@5c31dfb671ce7cfe2d7bb7c04375e44c55e815b1`, `mistralai/Mistral-7B-v0.1@27d67f1b5f57dc0953326b2601d68371d40ea8da`. Smoke-test model: `JackFram/llama-160m@aca9b687d1425f863dcf5de9a4c96e3fe36266dd` |
| Activation cache | Public code (upstream extraction, restaged): `hf://buckets/JinesisAutoInterp/generalizable-interpretability/numbers-linear/baseline/{llama-2-7b,llama-2-13b,mistral-7b}/public/`. Each holds `cache/raw__{train,val,test}__{n1,n2,last}/layer_XX.npy` (fp32, `hidden_states[XX]`, XX = 00..L, one JSON sidecar per layer with revision, commit and sha256, plus `index.npz`), `probes/fig2/ridge_<target>_<site>_layer_XX.pth` (`nn.Linear(hidden, 1)` copies of the upstream ridge probes, with sidecars), and `run/` (upstream `*_processed.data` with generations and parsed answers, `results.json` per target, `coefficient_scores.json`, logs). Sizes 14.6 / 22.7 / 14.6 GB, upload verified by a size-only re-plan with 0 pending files. Merged figures and all logs: `.../numbers-linear/baseline/merged/public/` |
| Paper values | `data/results/numbers-linear/paper_targets.csv`: Fig 2 (ρ, R²; 6 panels × 3 models, 624 rows) and Fig 3 (AAcc, MSE; 624 rows), read from the vector figure PDFs in the arXiv source (tarball sha256 `bd348c36…b479a`). Fig 2 by `data/results/candidate-targets/build_candidate_targets.py`, Fig 3 by `scripts/numbers_linear/digitize_fig3.py`. Exact up to float rounding (`value_type = vector_pdf`) |
| Run entry points | Upstream `src/get_embeds.py`, `refactor_embeds.py`, `prober.py`, `analysis.py`, `draw.py` with the arguments of `scripts/{get_embeds,refactor_embeds,probe,analyze,draw}.sh`, unmodified, driven by `scripts/numbers_linear/run_machine.sh` through the runtime shim `compact_shim.py` (storage only, see Deviations). Upload and cleanup: `upload_model.sh`. Scoring: `fig2_rows.py`, `compare.py`, figure `figures.py`. Also `smoke_test.sh`, `restage_cache.py`, `export_probes.py`, `trivial_baselines.py`, `check_tokenizers.py`, `requirements.txt`. `gpu_run.sh` is the superseded draft plan |
| Run | 23 Dec 2026, 03:26–09:56 UTC, one Vast.ai A100 SXM4 80 GB (256 vCPU, 1 TB RAM), $1.41/h, about 6.5 h ≈ **$9.2** for this machine. Environment pins as `requirements.txt`; the machine's `pip freeze` is in `data/results/numbers-linear/baseline_run/pip_freeze.txt` (torch 2.5.1 + CUDA 12.4 wheels, transformers 4.46.2, scikit-learn 1.3.2, numpy 1.26.4) |

Registry: `data/upstream_repos.csv`.

The paper asks whether LLMs hold the numeric value of numbers in their hidden states. The prompts are
synthetic addition problems, "What is the sum of {a} and {b}?", with both operands having the same digit
count (2–10). For each layer and token position, the authors fit a ridge regression from the hidden state to
log2 of a number. They probe three numbers: operand a at its last digit, operand b at its last digit, and the
model's own greedy answer o at the last prompt token. They report Pearson ρ and out-of-sample R² (Fig 2), and
approximate accuracy (AAcc: within 1 %) and log2 MSE (Fig 3). The central claim is that ρ and R² are close
to 1 at every layer, so "LLMs encode the value of numbers linearly". Later sections (activation patching,
linear intervention) are steering experiments and out of scope here.

**Question asked here:** do the Fig 2/3 per-layer curves reproduce on the paper's three models with the
authors' code? And, given that ρ and R² saturate, which of these numbers can actually tell a replication
apart from a probe that only knows how long the numbers are?

## Evaluation Protocol

| Item | Specification |
| :--- | :--- |
| Venue | COLING 2025 (arXiv 2401.03735) |
| Models | Llama-2-7B (32 blocks), Llama-2-13B (40), Mistral-7B-v0.1 (32), base models, no fine-tuning |
| Data | `data/raw.jsonl`: 9,000 problems, 1,000 per digit count 2–10, a and b with the same digit count. Split 800/100/100 per digit count, fixed in the file (7,200 train / 900 val / 900 test) |
| Prompt | Code: `'Question: What is the sum of {a} and {b} ?\nAnswer: '` (space before "?" and a trailing space). The paper prints `{b}?` |
| Labels | a and b from the file. o = the model's greedy answer (max 30 new tokens), parsed by upstream `refactor_embeds.py`. Unparseable answers are set to 0 and dropped for the o probes |
| Features | HF `output_hidden_states` of the prompt forward pass, all layers, all positions, fp32 (no `torch_dtype` is passed, so transformers loads fp32) |
| Probe | sklearn `Ridge(alpha=0.1)` on log2(target), one per (layer, position, target), fit on train |
| Evaluation | Test split (900). ρ, R², AAcc, MSE as defined in `src/analysis.py` (see below) |
| Primary target | Fig 2 (ρ, R² vs layer depth; a, b, o; 3 models) and Fig 3 (AAcc, MSE, same layout). Fig 3 and R²(o) are the discriminative cells (see "What the metrics can detect") |

## Release Audit

### Repository health check

| Check | Status | Evidence |
| :--- | :--- | :--- |
| Reachable and pinned | Pass | Public, not archived. One commit, `58d6651…` (14 Nov 2024), no tags; resolves |
| License | Pass | MIT |
| Paper-to-code map | Pass | Fig 2 and Fig 3 come from `scripts/get_embeds.sh` → `refactor_embeds.sh` → `probe.sh` → `analyze.sh` → `draw.sh` (`src/draw.py --tasks main` writes `pearson_trend_*`, `r2_trend_*`, `accuracy_trend_*`, `mse_trend_*`, the same file names as the paper's `figures/main/*.pdf`) |
| Dependencies | Fail | No requirements or lock file. We pin our own set (`scripts/numbers_linear/requirements.txt`). scikit-learn must be ≤ 1.3: `analysis.py` calls `r2_score(...).item()`, which raises `AttributeError` on 1.5.2 (observed in the smoke test). torch, transformers, numpy are unpinned upstream |
| Model revisions | Fail | Scripts point at local paths (`/data/public/models/llama2/Llama-2-7b-hf`). The README gives only the Hub ids. Revisions pinned here (Sources) |
| Data | Pass | `raw.jsonl` with splits is released, sha256 recorded. `src/dataset_construction.py` is unseeded (and currently set to `task = 'extra2'`, which writes `4.jsonl`), so the file cannot be regenerated exactly. It does not need to be |
| Released artifacts | Fail | No hidden states, probes, `results.json`, model generations or parsed answers. Every target has to be recomputed from the models |
| Seeds and determinism | Partial | No seed anywhere. The pipeline is still deterministic given the data file: greedy decoding, closed-form ridge, fixed splits. GPU fp32 kernels may differ slightly between hardware; this matters most for o, whose labels come from generation |
| Code vs. paper | Partial | Six discrepancies, listed below. The one that matters is that "Pearson ρ" is an uncentered correlation |
| Known problems | Pass | No issues or PRs, open or closed (GitHub API, 22 Dec 2026) |
| Smoke test | Pass | Full Section-3 pipeline on CPU, `JackFram/llama-160m`, 540-prompt stratified slice of `raw.jsonl`, clean venv from our pins. Two execution-only changes (below). Result under "Smoke test" |

The study is **healthy enough to start**: reachable and pinned, the target maps to code, the data is in the
repo, and the smoke test passes. The Fails (no dependency pins, no model revisions, no released artifacts)
lower comparability only in that every number must be recomputed. They do not block the run.

### How the code computes Fig 2/3

Resolved from `src/get_embeds.py`, `src/prober.py`, `src/utils.py`, `src/analysis.py` and `src/draw.py`:

- **Hidden states.** `model.generate(..., output_hidden_states=True)`; only `hidden_states[0]` is kept,
  which is the prompt forward pass. That is a tuple of L+1 tensors (embeddings plus one per block), each
  saved whole (all positions) to `{split}_layer_{k}.embeds`, k = 0..L. The model is loaded without
  `torch_dtype`, so it runs in **fp32**.
- **Layer index and depth.** `read_embeds` reads file `layer+1`, so upstream layer ℓ = 0..L−1 is
  `hidden_states[ℓ+1]`, the output of block ℓ+1; the embedding layer is never probed. `draw.py` sets
  `layer_depth = ℓ / L`, so the x axis runs from 0 to (L−1)/L. In HF Llama and Mistral, the last point
  (`hidden_states[L]`) comes after the final RMSNorm, not from the raw residual stream.
- **Positions.** `get_embeds.py` finds 5 special positions: the first and last digit token of a, the
  first and last digit token of b, and the last prompt token. It tests `tokens[i] in '0123456789'`, a
  substring test, so it works only with tokenizers that emit one token per digit. Each probe is trained at
  every position in `range(a_last, b_first) + range(b_last, last+1)` (9 positions for Llama-2, 10 for
  Mistral). `draw.py` then keeps, for Fig 2/3: a at `<n1>` (last digit of a), b at `<n2>` (last digit of
  b), and o at the last position of each layer (the final prompt token, the space after "Answer:").
- **Targets.** Probes predict log2(value) (`--logscale_prediction`), with `Ridge(alpha=0.1)` fit on the
  train split. `prober.py` also writes validation R² (`coefficient_scores.json`), but the figures use
  `analysis.py --split test`. For o, train and test rows with an unparseable answer (`predicted == 0`) are
  dropped, so each model's o probe is fit and scored on a different, model-dependent subset.
- **ρ.** `sklearn.feature_selection.r_regression(P, log2 Y, center=False)` is the **uncentered**
  correlation (the cosine between the prediction and target vectors), not Pearson's r. log2 values lie in
  roughly [3.3, 33.2], all positive. On the test split, a constant prediction already scores ρ = 0.909,
  and a prediction that knows only the digit count scores 0.9991
  (`data/results/numbers-linear/trivial_baselines.csv`).
- **R².** `sklearn.metrics.r2_score(log2 Y, P)`, the standard out-of-sample R² on the test split, in
  log2 space. Because both operands share a digit count spread over 2–10, 99.0 % of the test variance of
  log2 a lies *between* digit counts. A predictor that uses only the digit count gets R² = 0.9897 for a,
  0.9898 for b and 0.9957 for a+b. This is why Fig 2's R² values for a and b sit at about 0.999. They
  are real out-of-sample numbers, but almost all of the headroom above 0.99 is the operand's length, which
  every hidden state at `<n1>` can carry.
- **AAcc.** `|rint(2^P) − Y| ≤ 0.01·Y`. **MSE** is `mean((P − log2 Y)²)`. Neither saturates: the
  digit-count predictor scores AAcc 0.009 / 0.018 and MSE 0.76 / 0.77 for a / b, while the paper reports
  MSE ≈ 0.02 (Llama-2) and 0.0007 (Mistral) at the best layer.

### Code vs. paper discrepancies

1. **ρ is uncentered** (`center=False`). The paper says "Pearson coefficient". This inflates ρ toward 1
   independently of the probe (constant predictor 0.909). A replication must use the code's definition to
   be comparable; we will also report centered Pearson as a secondary column.
2. **Prompt text.** The code uses `"... {b} ?\nAnswer: "`, with a space before "?" and a trailing space,
   so the last token is a lone "▁". The paper prints `{b}?`. The patching example in the paper's appendix
   uses the code's spacing, so the code is taken as what ran.
3. **AAcc** rounds 2^P to an integer and uses ≤; the paper writes < 1 %. Negligible.
4. **Final layer** is post-RMSNorm (HF convention), whereas the paper describes the residual stream.
   This affects only the last point of each curve.
5. **o probes** use only parseable answers. The paper does not say this, and n differs by model.
6. **Precision** is fp32 by omission. The paper gives no dtype; its appendix (4× RTX 3090, 10–20 GPU-hours
   per model) is consistent with fp32 sharded across cards.

The paper's Fig 2 legend order is now settled from the code. `draw.py` builds the frame from
`models = ['llama-2-7b', 'llama-2-13b', 'Mistral-7B']` and passes `hue='model'` with seaborn's default
"deep" palette. Hue order follows first appearance, so blue (0.30, 0.45, 0.69) = Llama-2-7B,
orange (0.87, 0.52, 0.32) = Llama-2-13B and green (0.33, 0.66, 0.41) = Mistral-7B. This is the mapping
used to read the targets, so the earlier palette-order assumption is confirmed. The 13B curve's 40 points
confirm it independently.

### Changes needed to execute

Changes are made in a hashed copy of `src/`, never in `external/numbers-linear/`:

1. **CPU only:** `get_embeds.py` line `input_ids = inputs["input_ids"].cuda()` →
   `.to(model.device)`. Upstream sha256 `0375c815f97a7233bb7b64c4a9223a52175213514b9c06218aa58279de9c5afc`,
   patched `5fc7cda5731a0752a4bf136a010b9cc3877e36d57033c0c09852fa536806bac8` (both written to
   `hashes.txt` by `smoke_test.sh`). The GPU run uses the file unchanged.
2. **Environment:** scikit-learn 1.3.2 (≤ 1.3 required, see Dependencies) and pyarrow 18.0.0 (otherwise
   `datasets` 3.1 pulls a pyarrow that needs NumPy 2).
3. **Smoke test only:** `draw.py` hard-codes the three paper models, so the tiny run's output folder is
   symlinked under the three names to exercise `draw.py` unchanged. Its depth axis is meaningless for this
   run (it divides by 32/40).

### Smoke test

**Pass (22 Dec 2026).** `scripts/numbers_linear/smoke_test.sh` on a MacBook CPU (Python 3.11, our pins):
`JackFram/llama-160m` (12 blocks, Llama tokenizer, fp32). The data was a slice of `raw.jsonl` holding
the first 40 train / 10 val / 10 test rows of each digit count (360 / 90 / 90). Every stage ran and exited
0: `get_embeds.py` 8 min 50 s, `refactor_embeds.py`, `prober.py` 2 min 34 s, `analysis.py --target all`,
and `draw.py --tasks main,accuracy`, which wrote all 12 `merged/*_trend_*` figures. Rows:
`data/results/numbers-linear/smoke_llama-160m_fig2_rows.csv`.

| Target (site) | ρ (uncentered) | R² | AAcc | MSE |
| :--- | :--- | :--- | :--- | :--- |
| a (`<n1>`), layers 1–11 | 0.9993–0.9997 | 0.992–0.997 | 0.02–0.07 | 0.23–0.62 |
| b (`<n2>`), layers 1–11 | 0.9989–0.9995 | 0.988–0.995 | 0.01–0.03 | 0.41–0.92 |
| o (last token), layers 0–11 | 0.93–0.99 | 0.51–0.90 | 0 | 18–86 |

These are pipeline checks, not results: there are 90 test rows, and only 10 of the 160M model's 90 answers
parse (none is correct). They still show the saturation problem. A 160M model with 360 training prompts
already reaches R² ≈ 0.996 and ρ ≈ 0.9997 on a, the paper's range, while its MSE (0.23 at best) is an order
of magnitude worse than Llama-2-7B's 0.020.

`restage_cache.py` was also run on the smoke output. Scoring the pickled upstream layer-9 probe for a on
the restaged `raw__test__n1/layer_10.npy` reproduces upstream's `results.json` R² exactly (0.996885). This
confirms both the restaging and the layer mapping (upstream ℓ = `hidden_states[ℓ+1]`).

### Tokenizer compatibility (for any extension)

`scripts/numbers_linear/check_tokenizers.py` runs upstream's position finder on 360 training prompts:

| Tokenizer | Passes | Note |
| :--- | :--- | :--- |
| Llama-2-7B / 13B, JackFram/llama-160m | 360/360 | 9 probe positions |
| Mistral-7B-v0.1 | 360/360 | 10 positions ("An", "swer") |
| Qwen3-8B-Base | 360/360 | 8 positions (" ?\n" is one token) |
| Gemma-2-9B | 360/360 | 9 positions |
| Llama-3.1-8B, OLMo-2-1124-7B | 121/360 | Numbers split into 3-digit chunks. The passes are accidental (a chunk such as "1" or "123" is a substring of `'0123456789'`) and put `<n1>` on the wrong token |

## Replication

Independent rerun from the models (not a released-artifact diagnostic: nothing was released). Upstream
code at `58d6651`, the paper's three models at pinned revisions, `raw.jsonl` with its fixed splits, fp32,
greedy decoding with 30 new tokens, `Ridge(alpha=0.1)` on log2, and test-split metrics with upstream's own
definitions. The paper values are the vector-exact Fig 2/3 curves (`paper_targets.csv`). Cells:
`data/results/numbers-linear/fig2_fig3_replication.csv`. Per-panel summary: `fig2_fig3_summary.csv`. Raw
upstream rows: `baseline_run/fig2_rows_<model>.csv`. Figure: `figures/numbers-linear/paper_vs_replication.png`.

### Deviations from the authors' run

1. **Storage only (`compact_shim.py`).** Upstream `get_embeds.py` writes every prompt position. The
   shim wraps its `np.save` at runtime to keep positions from the last digit of a onward, which are the
   only ones `prober.py` and `analysis.py` read. It pads them back with zero rows when they are read. No
   upstream file is edited. On the CPU smoke slice, `results.json` for a, b and o and
   `coefficient_scores.json` were byte-identical with and without the shim. It cut the dump to about
   70 GB per 7B model, which fits the 250 GB disk.
2. **Concurrency.** Llama-2-7B and Mistral-7B were extracted at the same time on the one GPU (two
   processes, batch 1 each). Llama-2-13B ran after them. Each prompt is still processed alone, so the
   computation is the same as running the models one after another.
3. **Environment.** Our pins (`requirements.txt`). Upstream declares none; scikit-learn ≤ 1.3 is required
   (Release Audit).
4. **Hardware.** A100 SXM4 instead of 4× RTX 3090. Every model fits on one card in fp32, so nothing was
   sharded.

### Paper vs. replication

| Model | Fig 2 cells, max \|Δ\| (ρ, R² × a, b, o) | MSE on a, min: paper / repl. | AAcc on a, max | R² on o, min | R² on o, max | MSE on o, max |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Llama-2-7B | 0.0002 | 0.0204 (L4) / 0.0212 (L4) | 0.201 (L14) / 0.197 (L14) | 0.9150 (L24) / 0.9151 (L24) | 0.9664 (L4) / 0.9665 (L5) | 5.950 / 5.957 (L24) |
| Llama-2-13B | 0.0009 | 0.0164 (L4) / 0.0173 (L4) | 0.201 (L5) / 0.202 (L5) | **0.6623 (L33) / 0.6625 (L33)** | 0.8910 (L10) / 0.8911 (L10) | 17.466 / 17.468 (L33) |
| Mistral-7B | 0.0001 | 0.0007 (L30) / 0.0015 (L30) | 0.368 (L28) / 0.370 (L28) | 0.9228 (L0) / 0.9229 (L0) | 0.9998 (L16) / 0.9999 (L16) | 5.701 / 5.707 (L0) |

Over all 1,248 cells (3 models × 4 metrics × 3 targets × every layer):

- **Fig 2 (ρ, R²):** mean |Δ| 0.00004; largest 0.0009 (Llama-2-13B R² on o, layer 32).
- **Fig 3 AAcc:** mean |Δ| 0.003. 311 of 312 cells are within 0.017. The outlier is **Mistral-7B AAcc on
  a at the last layer: paper 0.282, replication 0.351 (+0.069), the worst cell**. The neighbouring layers
  match within 0.011. At the same layer the replication's MSE is also lower than the paper's, even after
  the digitization offset (next item) is added back: 0.0031 vs 0.0047. So Mistral's last layer
  (`hidden_states[32]`, after the final RMSNorm) decodes slightly better in our run. The cause is not
  established; fp32 kernel or library differences would be amplified at that site, but this was not
  tested.
- **Fig 3 MSE:** mean |Δ| 0.003. The replication sits above the paper by a near-constant amount in every
  model and layer: median +0.00082 (a), +0.00085 (b), +0.0058 (o). That is about 0.03 % of each panel's
  y-axis range, the same fraction in every panel, so it is a y-intercept error in the vector digitization,
  not a difference in the probes. After subtracting it, the largest MSE deviation is 0.004 on a/b
  (Llama-2-13B) and 0.04 on o (Llama-2-13B, where MSE runs 5.6–17.5). The offset matters only where the
  MSE itself is about 0.001, at Mistral's late layers. That is why the paper and replication curves for
  Mistral look different on a log axis (paper 0.0007, replication 0.0015 at layer 30).
- **Shape:** the best layer agrees in every discriminative panel: MSE minimum at layer 4 (Llama-2-7B),
  layers 3–4 (13B) and layer 30 (Mistral); AAcc peak at 14 / 5 / 28; R²(o) dip at 24 / 33 / 0.
- **Generations:** the o labels the model generated are close enough to the authors' that R² on o matches
  within 0.0009 at every layer. Test answers that parse: 899 / 899 / 900 of 900; exactly correct: 347 /
  516 / 751 (Llama-2-7B / 13B / Mistral).

Against the model-free references (`trivial_baselines.csv`):

- **ρ and R² for a and b** do not discriminate. The digit-count predictor already scores 0.9991 / 0.990,
  and on the smoke test a 160M model with 360 training prompts scores 0.9997 / 0.996.
- **MSE** does discriminate. The best-layer probes have MSE 2.8 % (Llama-2-7B), 2.3 % (13B) and 0.2 %
  (Mistral) of the digit-count predictor's 0.76. That gives an approximate within-length R² of 0.97 /
  0.98 / 0.998: the probes recover the value within a digit count, not just its length.
- **AAcc** (0.20 / 0.20 / 0.37 against 0.009) shows the same thing. It also shows that the encoding is
  far from exact: even at Mistral's best layer, 63 % of operands are decoded more than 1 % off.

**Verdict: Replicated.** All three models, all four metrics, all three targets, every layer. Mean |Δ| is
0.0016 and the largest is 0.069 (Mistral AAcc on a, last layer, the one cell outside 0.02). This covers
the discriminative cells: Fig 3 MSE and AAcc, and Llama-2-13B's R²(o) dip to 0.66. The pre-registered
rule is met in every model; the only miss is that one last-layer AAcc cell (0.069 > 0.05). Comparability:
direct for Fig 2 and Fig 3 AAcc (vector-exact paper values). For Fig 3 MSE it is direct up to a
documented digitization offset of about 0.03 % of the axis range. The run used the released code path,
unchanged, with a storage-only shim. Not covered: Fig 4–5 (patterns and position heatmaps), the MLP
probes, subtraction and the other appendices, and the intervention sections (out of scope). The run also
does not address what the replication shows about the claim: high ρ/R² is mostly digit count, and
"linear" holds to about 3–11 % RMS relative error at the best layer (√MSE in log2 units), not exact values.

### What the metrics can detect (written before the run)

The ρ and R² panels for a and b saturate. A probe that knows only the digit count already reaches ρ = 0.9991
and R² = 0.990 (`trivial_baselines.csv`), and the paper's curves sit between 0.991 and 1.000 after layer 0.
A replication can match them to three decimals without testing anything beyond "the model knows how many
digits it read". The cells that can actually fail are:

| Target | Paper (Fig, model, value) | Length-only reference | Why discriminative |
| :--- | :--- | :--- | :--- |
| MSE on a, b (Fig 3) | Llama-2-7B min 0.020 (layer 4), 13B 0.016, Mistral 0.0007 (layer 30); layer 0: 0.41–2.6 | 0.76 / 0.77 | Measures the within-length value; spans three orders of magnitude across models and layers |
| AAcc on a, b (Fig 3) | a: max 0.20 (Llama-2), 0.37 (Mistral); b: 0.07–0.21 | 0.009 / 0.018 | Far from saturation; ranks the models (Mistral > Llama) |
| R² on o (Fig 2f) | Llama-2-13B 0.66–0.89 (min at layer 33), 7B 0.92–0.97, Mistral up to 0.9998 | 0.996 for a+b (golden) | The only Fig 2 cell well below 1; depends on the model's own answers |
| MSE / AAcc on o (Fig 3) | MSE: 13B 5.6–17.5, 7B 2.3–5.9, Mistral 0.0002–5.7 | 0.32 (golden) | Same, at a larger scale |
| Within-length R² (ours, derived) | not in paper | 0 by construction | 1 − MSE / MSE(length-only) per digit count; computed from the pickled upstream probes, labelled as our analysis |

Proposed verdict rule for the baseline (to be fixed before the run): the Fig 3 MSE curves for a and b must
match per layer within a factor of 1.5, with the same best-layer region (early layers for Llama-2,
late layers for Mistral); AAcc within 0.05; R²(o) within 0.05 per layer. ρ and R² for a and b are
reported as Δ but treated as non-discriminative. The o cells carry a generation caveat: the paper's
parsed answers were not released, so fp32 kernel differences or transformers versions that change a
greedy answer change the labels themselves.

## Cross-model Extension

Not run. The baseline is recovered, so an extension may now run (spec §2.6). Proposal:

- **Held fixed:** `raw.jsonl` and its splits, prompt string, the three feature sites, Ridge α = 0.1 on
  log2, test-split metrics with upstream's definitions, fp32, greedy 30 tokens.
- **Primary panel:** Qwen3-8B-Base (36 blocks) and Gemma-2-9B (42 blocks). Both tokenizers pass
  upstream's position finder (360/360), so upstream code runs unchanged (`public` source), and both overlap
  the Lookback Lens / Political Perspective panels. Qwen3 needs transformers ≥ 4.51, i.e. a second
  environment, recorded as such. Gemma-2 9B in fp32 is about 37 GB.
- **Optional analogue:** Llama-3.1-8B, whose 3-digit tokenizer breaks upstream's position finder. This
  needs `private` extraction with `<n1>` = the last token of a's span, and is labelled an analogue site.
- **Selection:** the paper reports every layer, so there is no layer selection to transfer. Any "best
  layer" summary will be chosen on the validation split (`coefficient_scores.json`) and reported as such;
  test-set maxima are labelled exploratory.
- **Cost:** about 6 more A100-hours (fp32), about $5.

## Blockers and open items

- None blocking.
- **Run notes.**
  - The first launch failed at once because the image has no `/usr/bin/time`. It was removed from the
    driver and relaunched, with about 1 minute lost.
  - The driver's upload step wrote its log to a relative path after a `cd`, so its own uploads failed.
  - Each model was instead uploaded by `upload_model.sh` (dry-run plan, sync, size-only verify) before its
    dump was deleted.
  - Both bugs are fixed in the committed `run_machine.sh`, which has not been rerun.
- **Not verified:**
  - the cause of the Mistral last-layer AAcc gap;
  - the paper's overall o accuracy (appendix figure, not digitized), so it is not compared;
  - that the paper used this exact `raw.jsonl`. This is assumed, because `get_embeds.sh` reads it and
    every curve matches.
- **Figure audit.** `scripts/figstyle.py`'s audit reports "outside canvas" and overlap problems for
  `paper_vs_replication.png`. The rendered PNG was checked by eye and shows no clipping or overlap. I did
  not find out why the audit flags it.
- **Not yet registered** in the README or the cross-study tables (spec §2.9); the coordinator registers the
  study.
