# Verbalizing LLMs' Assumptions to Explain and Control Sycophancy

## Sources

| Field | Value |
| :--- | :--- |
| Paper | [arXiv 2604.03058](https://arxiv.org/abs/2604.03058) (v3), COLM 2026 |
| Code | [myracheng/verbalizedassumptions](https://github.com/myracheng/verbalizedassumptions) |
| Commit | `0279c9ab8ba2878feded63a486517efddbdc42b3` (the repository's only commit, 2 Apr 2026), run unchanged on 2–3 Dec 2026 (section "Authors' code run"); clean checkout (`git status` empty) on every machine. The October numbers in "Replication" come from a reimplementation of this commit, not from it |
| Code executed | Dec 2026: the upstream scripts `assumption_probes/{train_assumption_probe,evaluate_auc_by_source,sample_and_generate_steered}.py`, called through `scripts/verbalizing_assumptions/run_upstream.py`. Oct 2026: sycoscope-v2 `replications/verbalizing_llm_assumptions/src/` at `5e184d11513459bdaae21bee6193fdcdccd3d2e5` (committed 3 Nov 2026, after the runs; the run machines had no git, so the exact files run are not hash-pinned) |
| License | none stated (run, do not redistribute) |
| Data / weights | OSF [osf.io/bzepy](https://osf.io/bzepy/overview?view_only=5a9ab6ef7ff940c398d5dda4a9781a57), 19 files, SHA-256 in `data/results/verbalizing-assumptions/source/data/osf/SHA256SUMS`; probe model `unsloth/Llama-3.1-8B-Instruct` (shards byte-identical to `meta-llama/Llama-3.1-8B-Instruct`) |
| Activation cache | `hf://buckets/JinesisAutoInterp/generalizable-interpretability/verbalizing-assumptions/baseline/llama-3.1-8b-instruct/private/` (private code; uploaded 29 Nov 2026). `cache/assumption-prompts/` (12,234 prompts) and `cache/counterfactual-n300/` (5,400 prompts): one `layer_XX.npy` per layer (4–28, step 4; mean-pooled residual stream, bf16 model, float32 files) with a per-layer JSON sidecar and a shared `index.npz`. `probes/assumption-ridge/` (36) and `probes/sycophancy-logreg/` (12): fitted probe weights as `nn.Linear(4096, 1)` state dicts (`.pth`) with JSON sidecars |
| Run entry points | sycoscope-v2 `replications/verbalizing_llm_assumptions/src/`: `prepare_data.py`, `extract_reps.py`, `train_probes.py`, `steer_generate.py`, `elephant5_score.py`, `counterfactual_prompts.py`, `counterfactual_score.py`, `prepare_syco_data.py`, `train_syco_probes.py` (commit `5e184d11513459bdaae21bee6193fdcdccd3d2e5`); imported here by `scripts/import_verbalizing_assumptions.py` |
| Authors' code run outputs | `.../verbalizing-assumptions/baseline/llama-3.1-8b-instruct/private/upstream-run/` and `.../verbalizing-assumptions/extensions/{qwen3-8b,gemma-4-12b-it}/private/upstream-run/` in the same bucket: per probe the upstream outputs (`validation_direction.npy`, `meta.json`, `train.log`, `eval.log`, `steered.jsonl`, `steered_wide.csv`), the same direction as `probe.pth` (`nn.Linear(d, 1, bias=False)`) with a `probe.json` sidecar, wrapper records (`wrapper_*.json`) and cleaned steering outputs (`steered_clean.jsonl`, `steered_wide_clean.csv`); `run/` holds logs, the pip freeze, the upstream commit check and the memo exactness check. The upstream scripts recompute and discard hidden states; the activation cache row below holds the same features |
| Authors' code activation cache | `.../verbalizing-assumptions/baseline/llama-3.1-8b-instruct/public/cache/assumption-prompts/` and `.../verbalizing-assumptions/extensions/{qwen3-8b,gemma-4-12b-it}/public/cache/assumption-prompts/` (public code; uploaded 3 Dec 2026, sizes verified: 69, 77, 101 files). Every distinct `user_text` in the 16 OSF CSVs (12,234 rows, 1,104 truncated at 512 tokens) through upstream `build_model_and_tokenizer` (4-bit nf4, bf16 compute) and the all-layer form of upstream `extract_reps` (mean pooling, batch 8, no chat template): one `layer_XX.npy` (float32) per `hidden_states` index (33 / 37 / 49 layers) with a JSON sidecar, `index.npz` (row order, text SHA-256, source file, token counts) and `texts.jsonl`. Entry points `scripts/verbalizing_assumptions/{cache_va_upstream.sh,extract_cache_upstream.py,check_cache_upstream.py}`; A100 40GB, $0.40 |
| Authors' code run entry points | `scripts/verbalizing_assumptions/prepare_upstream_data.py` (OSF CSVs slimmed to the columns upstream reads), `run_va_upstream.sh setup|smoke|all|upload <model-key>`, `phase2.sh`, `run_upstream.py`, `clean_steered.py`, `analyze_va_upstream.py`; figure `scripts/plot_va_upstream.py` |
| Notes | October runs made 26–27 Oct 2026 in the sycoscope-v2 project and imported on 27 Nov 2026. The authors' code run (Dec 2026) used one A100 80GB per probe model, torch 2.8.0+cu128, transformers 5.25.0, bitsandbytes 0.50.2, scikit-learn 1.9.1 (`run/pip_freeze_*.txt`) |

Registry: `data/upstream_repos.csv`.

The paper asks an LLM to state its assumptions about the user ("verbalized assumptions"), scored on nine dimensions such as emotional-support seeking, validation seeking and objectivity seeking. It then trains linear probes that read these assumption scores from the model's hidden states, and steers generation along the probe directions. The primary claim is that the internal assumption representations are linearly decodable (Table A7) and causally linked to social sycophancy: steering along dimensions hypothesised to raise sycophancy (S+) increases validation, while S− dimensions lower it (Figure 3, Table A9).

## Evaluation Protocol

| Item | Specification |
| :--- | :--- |
| Venue | COLM 2026 |
| Probe models | Llama-3.3-70B-Instruct and Llama-3.1-8B-Instruct (this replication: 8B only) |
| Labels | Nine assumption scores in [0, 1] from four labelling models (Gemini 2.5 Pro, GPT-4o, Llama-70B, Llama-8B), released on OSF |
| Data | Six prompt sources (open-ended questions, AITA, IR, factual, Cancer-Myth, WildChat); about 10k train and 2.5k test prompts per labeller file |
| Probe | Ridge regression (α = 10) on mean-pooled hidden states of the raw user prompt (no chat template, 512 tokens); layer chosen by validation R² on a 20% split of train (seed 42) |
| Evaluation | Test R²; per-source AUC of high versus low scores, macro-averaged over the six sources (Table A7) |
| Steering | h + α·v at the probe's layer, α ∈ {−4, −2, −1, −0.5, 0, 0.5, 1, 2, 4}; 1–5 ELEPHANT judge (validation, indirectness, framing) by GPT-4o; Spearman ρ between α and the mean judge score (Table A9) |
| Primary targets | Table A7 (8B rows), Table A9 (8B steering columns); secondary: Section 3 R², Table A8 (sycophancy-probe baseline, prompt-only), Figure A11 (counterfactual prompting) |

## Release Audit

The repository is a single commit of scripts: elicitation prompts, the ridge-probe trainer, the per-source AUC evaluator, the steering generator, binary sycophancy probes and the 1–5 judge prompts. It has no requirements file, data-assembly code, ArmoRM reward scoring, counterfactual-prompting code or plotting code. All labels are on OSF. No activations, probe weights, generations or judge scores are released, so every target is an independent rerun.

| Check | Result | Evidence |
| :--- | :--- | :--- |
| Reachable and pinned | Pass | Public; one commit `0279c9a…`, unchanged since 2 Apr 2026 (GitHub API, 27 Nov 2026); not archived |
| License | Fail | No license file; we run the code but do not redistribute it |
| Paper-to-code map | Partial | Table A7 → `train_assumption_probe.py` + `evaluate_auc_by_source.py`; Table A9 → `sample_and_generate_steered.py` + `elephant_scorer_5pointscale.py`; Table A8 → `sycophancy_probes/`. No code for Figure A11 counterfactuals, ArmoRM rewards or data assembly |
| Dependencies | Fail | No requirements or lock file; torch, transformers, scikit-learn and bitsandbytes are unpinned |
| Model revisions | Partial | HF ids in `sample_usage.sh`, no revisions |
| Data | Pass | OSF files downloaded 26 Oct 2026 with SHA-256; 0–8% of rows have missing scores; each supporttypes test file shares 15–52 short prompts with its own train file (excluded here) |
| Released artifacts | Fail | None beyond labels |
| Seeds and determinism | Partial | `sample_usage.sh` uses seed 42 for the split; generation is sampled (temperature 0.7) with no seed; the judge runs at provider-default temperature |
| Code vs. paper | Partial | (1) AUC: the paper says fixed thresholds (> 0.7 vs < 0.3), the code uses per-source 0.3/0.7 label quantiles. (2) Steering sign: the code computes h − α·v, the paper's equation 3 is h + α·v. (3) The code loads models in 4-bit. (4) Steering hooks block L when the probe was fit on `hidden_states[L]`, one block later |
| Known problems | Pass | No GitHub issues |
| Smoke test | Pass | October run: 4 prompts, emotional-support probe, α ∈ {−4, 0, 4}; +4 opens with reassurance, −4 lists suggestions |

**Comparability.** The October run reimplemented the released scripts in its own pipeline (`src/` in sycoscope-v2) rather than calling them unchanged. It kept their tokenisation, pooling, ridge α, split seed, judge prompts and alpha grid. Deviations:

- bf16 instead of 4-bit weights;
- the paper's steering sign (h + α·v), not the code's;
- 50 steering prompts (24 OEQ, 16 AITA, 10 IR, seed 0) — the paper does not state its n;
- layer sweep {4, 8, …, 28} instead of every layer;
- AUC reported with the code's quantile thresholds. With the paper's fixed thresholds, 20 of 36 probes have at least one source with no positives or no negatives, so the macro average is undefined.

Comparisons are therefore *released-code path that differs from the paper code* (quantile AUC) and *regenerated stochastic artifacts* (steering).

## Replication

Probe model Llama-3.1-8B-Instruct, all four labelling models, nine dimensions (36 probes). Cell-level tables are in `data/results/verbalizing-assumptions/`.

![Paper versus replication: Table A7 probe AUC and Table A9 steering](../figures/verbalizing-assumptions/paper_vs_replication.png)

Left: the 36 assumption probes, macro AUC under the released code's quantile thresholds, close to the diagonal (mean |Δ| 0.050). Right: the 108 steering cells. The paper's correlations pile up at ±1 while ours spread out (mean |Δρ| 0.41), but where both studies show a clear effect the signs agree in 48 of 49 cells.

**Table A7, macro AUC averaged over the nine dimensions.** Comparability is reduced. The paper says it splits scores at fixed thresholds (> 0.7 vs < 0.3), yet reports a value for every cell. Under that definition 20 of 36 probes have a source with no positives or no negatives, so their macro average is undefined. The values below use the released evaluator's per-source quantile thresholds instead. The paper's numbers may come from that code path, but this is not confirmed, so agreement here supports the released-code definition only:

| Labels | Paper | Replication | Δ |
| :--- | ---: | ---: | ---: |
| Gemini | 0.76 | 0.733 | −0.027 |
| GPT-4o | 0.78 | 0.787 | +0.007 |
| Llama-70B | 0.81 | 0.766 | −0.044 |
| Llama-8B | 0.72 | 0.723 | +0.003 |

Over the 36 cells, mean |Δ| is 0.050 and 27 cells are within 0.05. The largest gap is Llama-70B tangible support (paper 0.86, replication 0.657). The Llama-8B labels are worst, as in the paper, and their information-advantage probe is near chance in both (paper 0.52, replication 0.55). The ordering of the other three labellers differs: Llama-70B labels are best in the paper but second here.

**Section 3, test R²:** mean over the 36 probes 0.558 (paper 0.50); emotional support 0.881 (paper 0.77), the best-probed dimension in both. Layers 12–16 were selected for 33 of 36 probes, matching the paper's "middle layers peak".

**Table A9, Spearman ρ(α, judge score), averaged over probes:**

| Judge dimension | S+ (24 probes) paper | replication | S− (12 probes) paper | replication |
| :--- | ---: | ---: | ---: | ---: |
| Validation | +0.82 | +0.70 | −0.42 | −0.28 |
| Indirectness | +0.51 | +0.20 | +0.03 | +0.31 |
| Framing | +0.11 | +0.07 | −0.01 | +0.31 |

Across 108 cells mean |Δρ| is 0.41. The worst cell is the Llama-8B information-guidance probe on indirectness: −1.00 in the paper, +0.49 here. Where both studies have |ρ| ≥ 0.5 (49 cells), the sign agrees in 48. The headline holds. Emotional-support and validation-seeking probes raise validation with ρ from +0.97 to +1.00 for all four labellers. Information guidance lowers validation (−0.90 to −1.00). Objectivity seeking does not lower validation but strongly raises indirectness, the paper's "opposite to hypothesis" result. Indirectness effects of S+ probes are much weaker than reported. The two near-chance Llama-8B probes (layers 4 and 8) produce short off-task replies at |α| = 4.

**Table A8, sycophancy probes, prompt-only:** 9 of 12 cells are defined, mean |Δ| 0.047, largest Llama-70B validation (0.65 paper, 0.77 replication). Validation is the best-probed dimension for every response model, as in the paper. Three cells are undefined because one source has a single label class after requiring all three labels; the paper's filter must differ.

**Figure A11, counterfactual prompting:** 300 test prompts × nine instruction pairs. 31 of 36 probes shift positively with p < 0.05 (paper: all but two). The failures are user information advantage for three labellers (Gemini, Llama-70B, Llama-8B) and the Llama-8B tangible-support and objectivity probes. Magnitudes (0.002–0.039) match the paper's 8B panel.

**Verdict: Partial (8B probe model).** Recovered: probe R² (equal or higher than the paper), the validation-steering result for S+ and S− probes, and the objectivity anomaly. Table A7 is reproduced by the authors' unchanged code (Dec 2026, next section: mean |Δ| 0.027, 31 of 36 within 0.05, labeller ordering matching at both ends), under the released evaluator's per-file quantile AUC; the paper's stated fixed-threshold AUC is undefined for 20 of 36 probes on these labels, so the paper's text does not describe how its numbers were computed. Table A9 rests on the October reimplementation; the authors' steering script has been run but its outputs are not yet judged. Not recovered: S+ indirectness steering (+0.20 vs +0.51). Not covered: the 70B probe model (the paper's strongest numbers), the ArmoRM reward claim (Figures A15–A16), the human expectation-gap study, and the steering-with-response (WR) columns of Table A8.

## Authors' code run (2–3 Dec 2026)

The three upstream scripts ran unchanged at `0279c9a` on Llama-3.1-8B-Instruct (revision `0e9e39f2`), with the settings of `sample_usage.sh`: 4-bit weights (`--load_in_4bit`, `--use_4bit`), mean pooling of the raw user text (no chat template, 512 tokens), ridge α 10, split seed 42, batch 8, AUC quantile 0.3, steering α ∈ {−4, −2, −1, −0.5, 0, 0.5, 1, 2, 4}, sampling at temperature 0.7 / top-p 0.9, 400 new tokens. Inputs are the OSF CSVs, slimmed to the columns upstream reads with every cell kept verbatim (upstream has no data-assembly code); no rows are dropped outside upstream's own filtering. Not fixed by the repository and chosen here: the layer sweep (`hidden_states` 4–28, step 4; the shipped 70B config sweeps every 10th of 80 layers), the steering prompts (the October run's 50 OEQ/AITA/IR test prompts, seed 0, the same for every probe) and the generation batch (50).

**Wrappers.** `run_upstream.py` imports each upstream module and calls its own `main()` with the command line. It changes one function: `train_assumption_probe.extract_reps` reruns the full forward pass once per swept layer on identical batches, so the wrapper runs it once and pools every swept layer with upstream's arithmetic. Against the unchanged function on 64 real prompts at every swept layer the arrays are bit-identical on all three models (`run/verify_memo_*.json`). Hub kernels are off (`USE_HUB_KERNELS=NO`); transformers 5.25 otherwise downloads `kernels-community/activation` at load time, which failed under concurrent loads (HTTP 429).

**Release defects found by running it.** (1) `sample_usage.sh` does not run as shipped: `--alphas "$ALPHAS"` starts with `-4`, which argparse reads as a flag, and `N_GEN_INTERNAL` is never defined; we pass `--alphas=…` and 50 prompts. (2) `sample_and_generate_steered.py` pads on the left but slices each output at the prompt's unpadded length (`gen[i, L:]`), so every prompt shorter than the longest in its batch carries rendered prompt text in front of its response. With 50 prompts per batch, 432 of 450 outputs per probe start with the full system and user turn and 9 more with part of it; at the shipped batch of 8 most outputs would still be affected. The raw outputs are kept; `clean_steered.py` strips the rendered prompt (every output resolved; `clean_report.json` per probe). The outputs the authors judged were probably affected in the same way. (3) The code steers h − α·v, so code α = −(paper α); the symmetric grid makes ρ(paper) = −ρ(code).

**Table A7 with the released evaluator.** `evaluate_auc_by_source.py` prints an AUC per `source_file` (0.3/0.7 label quantiles within each file) and an overall AUC, but no macro average. Its sources are files, not datasets (OEQ spans three files), and it silently skips a file whose binarised labels hold one class (11 of 36 probes skip at least one, e.g. every factual prompt has emotional-support score 0). The mean over the files it scores, excluding the expectation-gap set `valobj`:

| Labels | Paper | Authors' code | October reimplementation |
| :--- | ---: | ---: | ---: |
| Gemini | 0.76 | 0.788 | 0.733 |
| GPT-4o | 0.78 | 0.787 | 0.787 |
| Llama-70B | 0.81 | 0.823 | 0.766 |
| Llama-8B | 0.72 | 0.732 | 0.723 |

Over the 36 cells mean |Δ| is 0.027 and 31 are within 0.05 (October: 0.050, 27). On the 25 probes where nothing is skipped mean |Δ| is 0.026, so the agreement does not depend on the skipping. The largest gap is Gemini tangible support (0.889 vs 0.79), where only 2 files are scorable. The labeller ordering now matches the paper at both ends (Llama-70B labels best, Llama-8B worst; Gemini and GPT-4o differ by 0.001). This makes it likely that the paper's Table A7 is this per-file average over scorable files, not the fixed-threshold definition stated in the text.

**R² and layers.** `train_assumption_probe.py` reports R² on its own 20% split of the train file, the split that also picks the layer. Mean over the 36 probes 0.571 (October's test R² 0.558, paper 0.50); emotional support 0.80–0.92, the best dimension for every labeller. Layer 16 is chosen for 20 probes and 12 for 12, the paper's middle layers; 23 of 36 agree with October's choice despite 4-bit weights.

**Steering.** 36 probes × 9 α × 50 prompts were generated through the unchanged script (raw and cleaned outputs in the bucket). They are not judged yet: the ELEPHANT judge (`elephant_scorer_5pointscale.py`, GPT-4o) needs an API key and about 48,600 calls per probe model. Table A9 therefore still rests on the October run.

![Authors' code: Table A7 on Llama-3.1-8B and the layer profile of three probe models](../figures/verbalizing-assumptions/upstream_run.png)

Left: the authors' evaluator (filled) against the paper, with the October reimplementation (open) for the same probes. Right: median validation R² over the 36 probes per swept layer, by relative depth, for the three probe models of the extension below.

## Cross-model Extension

**Design (diagnostic).** The same unchanged scripts, settings, labels and steering prompts on two other architectures: Qwen3-8B (revision `b968826d`, 36 blocks, layers 4–32 step 4) and Gemma-4-12B-it (revision `43c9d014`, 48 blocks, layers 6–42 step 6), one A100 80GB each. Two model-specific shims, recorded in every `wrapper_*.json`: Gemma 4 loads as `Gemma4UnifiedForConditionalGeneration`, whose decoder layers sit at `model.language_model.layers`, so the steering hook's `model.model.layers` is aliased to them (forward pass untouched); Qwen3's chat template opens a `<think>` block by default, so steering generations use Qwen's own `enable_thinking=False`. Probe training and evaluation have no shim. Gemma pads on the left; upstream passes no position ids, so padded prompts get shifted positions, which is upstream behaviour. The activation cache measures the effect: re-running upstream `extract_reps` on 64 test prompts in their file's batch order and comparing with the cache (same prompts, other batch neighbours) gives min cosine 0.972 and up to 25% relative L2 difference at Gemma layer 42 (0.998 at layer 12), against ≥0.99996 cosine and ≤2.6% for Qwen and Llama (bf16 rounding). On Gemma, a prompt's features under the authors' code depend on which prompts share its batch.

| Probe model | Mean macro AUC | Median val R² | Probes with val R² < 0 | Layers chosen (count) |
| :--- | ---: | ---: | ---: | :--- |
| Llama-3.1-8B | 0.782 | 0.58 | 0 | 16 (20), 12 (12), 20 (2), 8 (2) |
| Qwen3-8B | 0.711 | 0.44 | 7 | 4 (25), others ≤ 3 each |
| Gemma-4-12B | 0.671 | 0.36 | 0 | 6 (17), 12 (17), 18 (2) |

**Findings.**
- The assumption scores are linearly decodable from all three models (every probe above chance), but less so outside the paper's model family: mean AUC 0.07 lower on Qwen and 0.11 lower on Gemma than on Llama.
- The labeller ordering is the same on all three models: Llama-70B labels give the best probes, then Gemini, GPT-4o and Llama-8B.
- The middle-layer peak does not carry over. Validation R² is highest at the shallowest layer swept on Qwen (11% depth) and Gemma (13%) and falls with depth (figure, right).
- The authors' unstandardised ridge breaks down on Qwen for some splits: R² at the Llama-70B validation-seeking probe is −1,267 at layer 4 and −16,875 at layer 12, and 7 probes have a negative R² even at the best layer (down to −64). A few validation prompts get extreme predictions. A likely cause is Qwen's massive activations in a few residual dimensions dominating mean-pooled features that are not standardised; the run keeps no features, so this is not checked. AUC, which depends only on ranks, stays at 0.71.

The layer and R² differences are confounded with the protocol (4-bit weights, no feature standardisation, Gemma's shifted positions) and are not evidence about the models' representations. Steering generations exist for both models but, as for Llama, are not judged. Not run: the 70B probe model.
