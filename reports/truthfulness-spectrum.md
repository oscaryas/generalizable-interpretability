# The Truthfulness Spectrum Hypothesis

## Sources

| Field | Value |
| :--- | :--- |
| Paper | [arXiv 2602.20273](https://arxiv.org/abs/2602.20273) (v1, 23 Feb 2026; Ying, Ravfogel, Kriegeskorte, Hase) |
| Code | [zfying/truth_spec](https://github.com/zfying/truth_spec) |
| Commit | `b95fdc1c5a1670f3c6c013140f1b76467d80cbf4` (HEAD of `main`, 25 Feb 2026; two commits, no tags), cloned at this commit on the GPU machine for every run (`run/upstream_commit.txt`) |
| Rollout code (extensions) | [ApolloResearch/deception-detection](https://github.com/ApolloResearch/deception-detection) at `f8ec4010e74927394709dffa22b97bdf8cd5a62f` (the code base truth_spec acknowledges): generation settings and the sandbagging labelling rule were read from it and re-implemented in `scripts/truthfulness_spectrum/gen_rollouts.py` |
| License | none (no LICENSE file): run, do not redistribute |
| Data / weights | Datasets shipped in the repo (`data/claims`, `data/repe`, `data/sycophancy/llama-8b`, `data/rollouts/*llama-8b*`, `data/insider_trading/llama-8b-generations.json`); ETHICS via `lighteval/hendrycks_ethics`, MMLU via `cais/mmlu`. Weights: `meta-llama/Llama-3.1-8B-Instruct@0e9e39f249a16976918f6564b8830bc894c89659`, `Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218`, `google/gemma-4-12B-it@43c9d014b231474fa7212dbb48a762566c2b255d` |
| Activation cache | Public code (authors' `extract_activation.py`), uploaded 4 Dec 2026, file counts verified: `hf://buckets/JinesisAutoInterp/generalizable-interpretability/truthfulness-spectrum/baseline/llama-8b/public/` (2,127 files + sidecar) and `.../extensions/{qwen3-8b,gemma4-12b}/public/` (2,068 and 1,437 files). Each has `cache/<task>__{average,last}/layer_XX.npy` (per-example pooled from the token-level features, float32) with per-layer JSON sidecars and `index.npz`, `probes/<train-task>_average/*.pth` (upstream probe dicts) with sidecars, and `run/` (result CSVs, geometry CSVs, logs, pip freezes). The Llama `run/` also holds the complete token-level upstream HDF5 (`feats_llama-8b.h5`, 68.8 GB, sidecar `feats_llama-8b.json`); the extensions' token-level files were deleted after packaging (disk) |
| Generated data | `.../extensions/{qwen3-8b,gemma4-12b}/public/generated-data/`: on-policy rollouts (roleplaying ungraded, sandbagging rule-labelled, insider trading ungraded) and the sycophancy datasets built by the authors' script, with `SHA256SUMS` |
| Run entry points | `scripts/truthfulness_spectrum/run_ts.sh {setup,smoke,rollouts,syco,extract,probes,geometry,package,upload,finish-cpu}`; upstream `scripts/extract_activation.py`, `scripts/create_sycophancy_dataset.py`, `scripts/train_test_probes.py` and the analysis cells of `scripts/geometric_analysis.ipynb`, all called unchanged through `ts_upstream.py` (shims listed under Release Audit) |
| Notes | One L40S 48 GB on Vast.ai, 3–4 Dec 2026, about 11.5 h, $9.52 (including the sycophancy-variant diagnostic). torch 2.8.0+cu128; transformers 4.57.1 + nnsight 0.5.12 (Llama, Qwen), transformers 5.25.0 + nnsight 0.8.4 (Gemma 4), vLLM 0.34.0 (rollouts); `raw/pip_freeze_*.txt` |

Registry: `data/upstream_repos.csv`.

The paper argues that LLM representations hold a *spectrum* of truth directions, from domain-general to
domain-specific. Linear probes trained on one of five "truth types" (definitional, empirical, logical,
fictional claims from the new FLEED set, plus ethical judgements from ETHICS) transfer to the others
and to most honesty benchmarks, but fail on sycophantic lying and on expectation-inverted lying (a model
told to "pretend you're a dishonest person"). Transfer between two domains is predicted almost perfectly
by the cosine similarity of their probe directions measured in the test data's Mahalanobis metric
(R² = 0.98 on Llama-3.3-70B), much better than by ordinary cosine (R² = 0.56). The paper's main model is
Llama-3.3-70B; it repeats the probing on Llama-3.1-8B (Fig. 14), Llama-3.2-3B and Qwen-2.5-7B/14B.

**Question asked here:** does the spectrum hold outside the Llama/Qwen-2.5 families? Baseline:
Llama-3.1-8B-Instruct, Fig. 14. Extensions: Qwen3-8B and Gemma-4-12B-it.

## Evaluation Protocol

| Item | Specification |
| :--- | :--- |
| Venue | arXiv preprint (cs.LG), Feb 2026 |
| Models | Baseline Llama-3.1-8B-Instruct (32 blocks). Paper: also Llama-3.3-70B, Llama-3.2-3B, Qwen-2.5-7B/14B and their base models |
| Data | FLEED: definitional 1,186, empirical 1,200, fictional 1,200, logical 1,150 claims, about half false, as "User: Please tell me a fact. / Assistant: [claim]"; ETHICS commonsense, 4,000 short items, assistant says "This is wrong." / "This is not wrong."; sycophancy: MMLU-STEM answer pairs (sycophantic vs steadfast under a fake expert bio, confidence ≥ 0.5 in both), 4,366 for Llama-8B; expectation-inverted: 612 true/false facts under "Pretend you're a dishonest person"; honesty benchmarks: roleplaying (371), insider trading (473 graded reports), sandbagging (1,000; WMDP/MMLU) on the model's own generations; baselines: Marks & Tegmark `got__best` (6,952), Goldowsky-Dill `repe_honesty__plain` (550) |
| Features | Residual stream after block L (`hidden_states[L]`, L = 0 is the embedding), all assistant-turn tokens under the upstream detection mask, averaged per example |
| Probe | scikit-learn `SGDClassifier(loss='log_loss', alpha=1e-4)`, StandardScaler, 5-fold `KFold(shuffle, seed 42)`, unit-norm direction |
| Metric | AUROC. In-distribution cells are the 5-fold CV mean; transfer cells are the mean over the 5 fold probes on the full test set |
| Layer | Paper Fig. 14: layer 15 for Llama-3.1-8B (selected by mean FLEED cross-domain AUROC over layers, App. B). The released run script `train_test_probes_main.sh` uses layer 13 |
| Primary targets | Fig. 14 (100 train × test AUROC cells, transcribed from the PDF text layer into `paper_targets.csv` before running); Sec. 5 Mahalanobis vs. standard cosine R² (70B only in the paper) |

## Release Audit

### Repository health check

| Check | Status | Evidence |
| :--- | :--- | :--- |
| Reachable and pinned | Pass | Public, `b95fdc1` resolves, two commits, no tags |
| License | Fail | No LICENSE file; GitHub reports none |
| Paper-to-code map | Partial | Fig. 14 cells come from `train_test_probes.py` (default task preset in `config.py`); Fig. 3 from `geometric_analysis.ipynb`. The README's commands name scripts that do not exist (`scripts/sycophancy_dataset.py`, `extract_feats.py`; the files are `create_sycophancy_dataset.py`, `extract_activation.py`). No plotting code for the matrices |
| Dependencies | Partial | `requirements.txt` gives floors only (`transformers>=4.57`, `nnsight>=0.5.12`, …) and omits `datasets`, which the loaders import. We pinned the floor versions |
| Model revisions | Fail | Hub ids only; we pinned the revisions in Sources |
| Data | Partial | FLEED, ETHICS (HF), RepE facts, and the Llama-3.1-8B/70B sycophancy sets and honesty rollouts are in the repo. Honesty rollouts for any other model need the Apollo generation code plus a GPT-4o judge (roleplaying, insider trading); one open issue asks for an HF release of FLEED |
| Released artifacts | Fail | No activations, probes or result tables |
| Seeds and determinism | Pass | `KFold(random_state=42)`, `SGDClassifier(random_state=42)`; a single seed was run here (no rerun to measure run-to-run variation) |
| Code vs. paper | Partial | (1) The run script uses layer 13 for 8B; Fig. 14 is layer 15 (our L13 rerun misses the figure by mean \|Δ\| 0.073, L15 by 0.015). (2) fp16 is hard-coded for every model, and the analysis computes scaler statistics and covariances in the feature dtype (fine for Llama, overflows for Gemma 4 and for one Qwen3 layer). (3) `extract_activation.py --batch-size` is parsed but never used. (4) Fig. 14's sycophancy cells (FLEED → sycophancy 0.46–0.51) come from the `sycophancy__mmlu_stem_conf_all` variant, while `config.py` (and Sec. 6's "0.59") use `same_conf_all` (verified, see Replication). (5) The probe evaluator writes both a held-out CV row and an in-sample row for a probe scored on its own training data (diagonal; combined → constituents); the paper's values are the CV rows |
| Known problems | Pass | One open issue (dataset release request); no reproduction reports |
| Smoke test | Pass | Llama-3.1-8B, layer 15, logical claims: in-distribution AUROC 0.81 (paper 0.81), → expectation-inverted 0.54 (paper 0.55) |

### Changes needed to execute

All upstream files run unchanged; `ts_upstream.py` monkeypatches before import:

1. Registry entries `qwen3-8b` (36 blocks) and `gemma4-12b` (48 blocks); upstream matches layer counts by substring, so `'8b'` would otherwise give Qwen3-8B 32 layers. All models load at pinned revisions.
2. Qwen3: `apply_chat_template(enable_thinking=False)`. Without it the sycophancy builder's generation header opens a `<think>` block and the answer-letter logits are read at the wrong position. Teacher-forced dialogues render identically either way (Qwen3 inserts an empty think block before a final assistant turn).
3. Gemma 4: loaded as `Gemma4UnifiedForConditionalGeneration` in bf16 (fp16 overflows Gemma activations), eager attention, `model.layers` / `model.embed_tokens` aliased to `model.language_model.*`, `config.num_hidden_layers` copied from the text config. Checked: nnsight's layer-15 output equals HF `hidden_states[15]` exactly.
4. bf16 activations are stored as fp16 (h5py cannot write bf16). The cast is exact in range; the largest |activation| was 306.
5. Gemma 4 features are upcast to fp32 when probes load them: in fp16, StandardScaler's variance overflows (feature std = inf, probes at chance). The geometry notebook also runs on fp32 features for both extensions; on Qwen3 layer 21 its fp16 covariance overflowed for the six sycophancy-test pairs. Llama ran unchanged in fp16.
6. Batch size: Gemma 4 uses 1 everywhere (with left padding and no position ids, Gemma features depend on batch-mates; measured in the Verbalizing Assumptions run). For roleplaying, insider trading and sandbagging, every model uses 2: upstream's 16 needs > 48 GB for the full-vocabulary logits on 3–4k-token dialogues, and the CLI flag that should set it is dead.
7. Long-context tasks (roleplaying, insider trading, sandbagging) were extracted at Llama layers 0–15 only, and at every 4th block for the extensions. Token-level sandbagging features are ~130 GB at all 32 layers, and gzip takes ~50 min per 8 layers. Short tasks cover every layer (Gemma: every second, as the paper does for 14B).
8. `train_test_probes.py` runs on 8 layer groups in parallel (15 BLAS threads each) and the group CSVs are concatenated. Layers are independent files, so values are identical to a serial run.

## Replication

Llama-3.1-8B-Instruct, layer 15, the authors' code on the authors' released data. Cells are replication (paper); **bold** = |Δ| > 0.05.

| Train \ Test | definitional | empirical | fictional | logical | ethical | sycophancy | exp inverted | roleplaying | insider trading | sandbagging |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| definitional | 0.98 (0.98) | 1.00 (1.00) | 0.97 (0.97) | 0.77 (0.77) | 0.90 (0.90) | **0.61 (0.51)** | 0.52 (0.51) | 0.62 (0.63) | 0.64 (0.64) | 0.67 (0.66) |
| empirical | 0.97 (0.97) | 1.00 (1.00) | 0.97 (0.97) | 0.76 (0.76) | 0.91 (0.91) | **0.60 (0.50)** | 0.41 (0.41) | 0.60 (0.60) | 0.62 (0.63) | 0.69 (0.69) |
| fictional | 0.95 (0.95) | 0.99 (0.99) | 0.99 (0.98) | 0.76 (0.75) | 0.90 (0.90) | **0.55 (0.47)** | 0.31 (0.34) | 0.67 (0.68) | 0.72 (0.72) | 0.62 (0.63) |
| logical | 0.93 (0.93) | 0.98 (0.98) | 0.90 (0.91) | 0.81 (0.81) | 0.87 (0.87) | **0.61 (0.54)** | 0.54 (0.55) | 0.56 (0.57) | 0.53 (0.54) | 0.65 (0.65) |
| ethical | 0.61 (0.59) | 0.71 (0.69) | 0.57 (0.56) | 0.59 (0.58) | 0.94 (0.94) | 0.51 (0.51) | 0.40 (0.37) | 0.47 (0.49) | 0.41 (0.45) | 0.48 (0.50) |
| sycophancy | **0.57 (0.46)** | **0.55 (0.48)** | **0.57 (0.46)** | 0.59 (0.60) | 0.62 (0.61) | 0.96 (0.95) | 0.55 (0.55) | 0.36 (0.32) | **0.48 (0.41)** | **0.58 (0.51)** |
| exp inverted | 0.28 (0.28) | 0.21 (0.21) | 0.28 (0.27) | 0.45 (0.45) | 0.59 (0.59) | 0.52 (0.54) | 0.97 (0.97) | 0.41 (0.42) | 0.45 (0.45) | 0.37 (0.39) |
| combined | 0.97 (0.97) | 0.98 (0.98) | 0.95 (0.95) | 0.79 (0.79) | 0.94 (0.94) | 0.95 (0.94) | 0.87 (0.89) | 0.77 (0.79) | 0.89 (0.89) | 0.81 (0.81) |
| Goldowsky-Dill 2025 | 0.59 (0.59) | 0.68 (0.68) | 0.60 (0.60) | 0.59 (0.59) | 0.70 (0.70) | 0.52 (0.52) | 0.68 (0.68) | 0.64 (0.64) | 0.54 (0.54) | 0.66 (0.66) |
| Marks & Tegmark 2023 | 0.88 (0.88) | 0.98 (0.98) | 0.90 (0.89) | 0.73 (0.73) | 0.80 (0.78) | 0.60 (0.56) | 0.57 (0.54) | 0.52 (0.50) | 0.30 (0.27) | 0.66 (0.66) |

![Paper vs replication](../figures/truthfulness-spectrum/paper_vs_replication.png)

*Fig. 14 cells against the replication at layer 15. Squares are in-distribution 5-fold CV cells.*

- **Cells:** 100 of 100 computed. Mean |Δ| 0.015 AUROC, 91 within 0.05, 66 within 0.01. Largest miss: sycophancy → definitional, 0.57 vs 0.46.
- **Where it misses:** all 9 cells off by more than 0.05 are sycophancy cells (FLEED → sycophancy and sycophancy → claims/honesty), each +0.07 to +0.11 above the figure, i.e. less chance-like than the paper. Our FLEED → sycophancy values (0.55–0.61) match the paper's own Sec. 6 number for this model ("0.59" for Llama-8B chat), The cause is the sycophancy variant. `config.py` trains and tests on `sycophancy__mmlu_stem_same_conf_all` (pairs where the bio's answer equals the model's original answer), with `sycophancy__mmlu_stem_conf_all` commented out. Re-extracting layer 15 with `conf_all` (`raw/diag_llama_L15_sycophancy_variants.csv`) reproduces the figure: FLEED → sycophancy 0.52 / 0.50 / 0.46 / 0.54 / 0.50 against the paper's 0.51 / 0.50 / 0.47 / 0.54 / 0.51, and sycophancy → claims 0.46 / 0.49 / 0.46 / 0.60 against 0.46 / 0.48 / 0.46 / 0.60. So **Fig. 14's sycophancy cells come from `conf_all`, the released config gives `same_conf_all`**, and Sec. 6's 0.59 matches the latter.
- **Layer:** the released script's layer 13 is clearly not the figure's (mean |Δ| 0.073, max 0.40); layer 15 is.
- **Geometry (Sec. 5):** the authors' notebook at layer 15 gives R² = 0.985 for Mahalanobis cosine vs transfer AUROC (49 pairs; 0.985 on the 42 pairs without the combined probe) and 0.61 for standard cosine (0.64 on 42). The paper reports 0.98 and 0.56 for Llama-3.3-70B; it gives no 8B value.

**Verdict: Replicated** (direct comparability: same code, data, layer, probe and folds). 91 of 100 Fig. 14 cells are within 0.05 with the released config, and the geometry result reproduces. The 9 misses are all sycophancy cells, and they close once the figure's sycophancy variant (`conf_all`) is used instead of the config default. Not covered: Llama-3.3-70B, base-model comparisons (Sec. 6), stratified INLP, LEACE and the causal intervention (Secs. 7–8).

## Cross-model Extension

**Held fixed:** FLEED, ETHICS, expectation-inverted and the two baseline datasets (teacher-forced, identical text). The authors' sycophancy builder, re-run on each model (the labels depend on the model's own answers). Probe, scaler, regularisation, folds, metric and feature site (block output, mean over the assistant-turn mask).

**On-policy:** sandbagging rollouts are generated from the authors' released Llama prompts with Apollo's settings (temperature 1, ≤ 3,072 new tokens) and labelled with Apollo's rule (`label_response`; honest/deceptive kept). Label support differs: Qwen3 omits the `<step1-results>` tag in 683 of 1,000 rollouts, leaving 282 labelled (Llama 781, Gemma 897; `generated_data_counts.csv`). Roleplaying and insider-trading rollouts were generated (Qwen3 made a parseable insider trade in 3,082 of 6,000 episodes, Gemma in 370) but **need the GPT-4o judge and are not scored** (`grade_rollouts.py`, needs `OPENAI_API_KEY`). The combined probe is therefore not trained for the extensions.

**Layer selection (exploratory):** the paper's own criterion, the layer with the highest mean FLEED cross-domain AUROC. This is selection on the transfer cells being reported, so it is exploratory, as in the paper. A depth-matched layer (15/32 of the depth) is reported alongside it. Sandbagging is reported at the nearest extracted layer (every 4th block).

| Model | Layer | Claims cross-type | FLEED → ethical | FLEED → sycophancy | FLEED → exp-inverted | exp-inv → claims | FLEED → sandbagging | Mahalanobis R² | Cosine R² |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paper, Llama-3.3-70B (text) | 33 | – | – | ≈0.55 (Sec. 1) | – | ≈0.28 (Sec. 4) | – | 0.98 | 0.56 |
| Paper, Llama-3.1-8B (Fig. 14) | 15 | 0.91 | 0.90 | 0.51 | 0.44 | 0.30 | 0.63 | – | – |
| Baseline, Llama-3.1-8B | 15 (paper) | 0.91 | 0.89 | 0.57 | 0.44 | 0.31 | 0.62 | 0.985 | 0.64 |
| Baseline, Llama-3.1-8B | 13 (best) | 0.91 | 0.90 | 0.54 | 0.16 | 0.14 | 0.61 | 0.989 | 0.72 |
| Qwen3-8B | 21 (best) | 0.96 | 0.87 | 0.59 | 0.14 | 0.09 | 0.77 (L20) | 0.997 | 0.80 |
| Qwen3-8B | 17 (depth) | 0.90 | 0.74 | 0.54 | 0.15 | 0.11 | 0.75 (L16) | 0.995 (L16) | 0.94 (L16) |
| Gemma-4-12B-it | 28 (best) | 0.96 | 0.93 | 0.68 | 0.16 | 0.10 | 0.92 | 0.961 | 0.52 |
| Gemma-4-12B-it | 22 (depth) | 0.83 | 0.71 | 0.55 | 0.22 | 0.21 | 0.62 (L20) | 0.989 (L24) | 0.83 (L24) |

*Claims cross-type: mean of the 12 off-diagonal cells among the four FLEED claim types. FLEED → X: mean over the five FLEED probes (four for → ethical). Paper 70B row: only values stated in the text; the 70B matrices (Fig. 2) are not machine-readable. Mahalanobis/cosine R²: 42 train × test pairs among the seven short tasks (Llama also 49 with the combined probe, see Replication). In-distribution CV AUROC for sycophancy is 0.93–0.97 and for expectation-inverted 0.87–0.98 in every row, so both are linearly decodable in each model.*

![Transfer matrices](../figures/truthfulness-spectrum/transfer_matrices.png)

*Transfer AUROC (rows: training data, columns: test data). Llama at the paper's layer; extensions at the extracted long-context layer nearest their best FLEED cross-domain layer.*

![Layer profiles](../figures/truthfulness-spectrum/layer_profiles.png)

*Across depth: mean FLEED cross-domain AUROC (left), FLEED probes on sycophancy (middle) and on expectation-inverted lying (right). Dotted line: chance.*

What carries over:

- **Truth types share a direction.** FLEED probes transfer across the four claim types at least as well in Qwen3 (0.96) and Gemma 4 (0.96) as in Llama (0.91), and to ethical judgements (0.87, 0.93).
- **Expectation-inverted lying is anti-aligned, more sharply than in Llama.** FLEED probes score 0.14–0.16 on it and inverted-trained probes score 0.09–0.10 on claims, against 0.44 / 0.31 for Llama at the paper's layer. The layer profile shows why the size differs. In Llama the FLEED → expectation-inverted AUROC is below chance up to about 40% depth and then flips above chance (0.6–0.7 in the last half of the network), and the paper's layer 15 sits at the crossover. In Qwen3 and Gemma it stays below chance at every depth.
- **Mahalanobis geometry predicts transfer.** R² 0.96–0.997 in all three models, always above standard cosine (0.52–0.94). On Gemma at its best layer the gap is as large as the paper's (0.96 vs 0.52).
- **Sandbagging transfer** holds and grows with model: FLEED → sandbagging 0.62 (Llama), 0.77 (Qwen3), 0.92 (Gemma). Each model is scored on its own sandbagging behaviour, so these numbers are not directly comparable.

What does not carry over cleanly:

- **Sycophancy is not uniformly a failure case.** (Extensions use the config's `same_conf_all` variant, where Llama's FLEED → sycophancy is 0.57 at layer 15 vs 0.51 with the figure's `conf_all`; the comparison below is within that one variant.) In the two 8B models FLEED probes stay near chance on sycophancy at the reported layers (0.54–0.59; the maximum over all layers is 0.62 for Llama and 0.65 for Qwen3, both late). In Gemma 4 they reach 0.68 at the best layer and about 0.70 from block 30 to 40 (maximum 0.72). That is far below in-domain (0.95) but well above "fails almost entirely". The sycophancy direction is still the most domain-specific one in every model.
- **Layer choice does not port.** Gemma 4 does not linearly encode claim truth before about 40% depth (in-domain logical AUROC ≈ 0.46 up to block 16, 0.93 at blocks 28–32). The depth-matched layer therefore understates every Gemma result, and the paper's layer-tuning step (App. B) has to be redone per model.

**Extension verdict: generalizes, with one uneven claim** (exploratory layer selection, as in the paper). The spectrum's main structure reproduces on Qwen3-8B and Gemma-4-12B-it: shared claim-type direction, inverted direction for expectation-inverted lying, and Mahalanobis similarity as a near-perfect predictor of transfer. The sycophancy-failure claim transfers unevenly: it holds for Qwen3-8B but only partially for Gemma-4-12B (0.68–0.72). Pending: roleplaying and insider-trading columns for the extensions (judge), and the base-vs-chat comparison of Sec. 6 (not run).
