# Verbalizing LLMs' Assumptions to Explain and Control Sycophancy

## Sources

| Field | Value |
| :--- | :--- |
| Paper | [arXiv 2604.03058](https://arxiv.org/abs/2604.03058) (v3), COLM 2026 |
| Code | [myracheng/verbalizedassumptions](https://github.com/myracheng/verbalizedassumptions) |
| Commit | Not run: the upstream scripts were reimplemented, not executed. Inspected snapshot `0279c9ab8ba2878feded63a486517efddbdc42b3` (the repository's only commit, 2 Apr 2026) is what the reimplementation followed |
| Code executed | sycoscope-v2 `replications/verbalizing_llm_assumptions/src/` at `5e184d11513459bdaae21bee6193fdcdccd3d2e5` (committed 3 Nov 2026, after the runs; the run machines had no git, so the exact files run are not hash-pinned) |
| License | none stated (run, do not redistribute) |
| Data / weights | OSF [osf.io/bzepy](https://osf.io/bzepy/overview?view_only=5a9ab6ef7ff940c398d5dda4a9781a57), 19 files, SHA-256 in `data/results/verbalizing-assumptions/source/data/osf/SHA256SUMS`; probe model `unsloth/Llama-3.1-8B-Instruct` (shards byte-identical to `meta-llama/Llama-3.1-8B-Instruct`) |
| Activation cache | `hf://buckets/JinesisAutoInterp/generalizable-interpretability/verbalizing-assumptions/baseline/llama-3.1-8b-instruct/private/` (private code; uploaded 29 Nov 2026). `cache/assumption-prompts/` (12,234 prompts) and `cache/counterfactual-n300/` (5,400 prompts): one `layer_XX.npy` per layer (4–28, step 4; mean-pooled residual stream, bf16 model, float32 files) with a per-layer JSON sidecar and a shared `index.npz`. `probes/assumption-ridge/` (36) and `probes/sycophancy-logreg/` (12): fitted probe weights as `nn.Linear(4096, 1)` state dicts (`.pth`) with JSON sidecars |
| Run entry points | sycoscope-v2 `replications/verbalizing_llm_assumptions/src/`: `prepare_data.py`, `extract_reps.py`, `train_probes.py`, `steer_generate.py`, `elephant5_score.py`, `counterfactual_prompts.py`, `counterfactual_score.py`, `prepare_syco_data.py`, `train_syco_probes.py` (commit `5e184d11513459bdaae21bee6193fdcdccd3d2e5`); imported here by `scripts/import_verbalizing_assumptions.py` |
| Notes | Runs made 26–27 Oct 2026 in the sycoscope-v2 project and imported on 27 Nov 2026; no model was rerun for this report |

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

**Verdict: Partial (8B probe model).** Recovered: probe R² (equal or higher than the paper), the validation-steering result for S+ and S− probes, and the objectivity anomaly. Table A7 is *not confirmed*: the averages match the paper only under the released code's quantile AUC, and the paper's stated fixed-threshold AUC is undefined for 20 of 36 probes on these labels. Not recovered: S+ indirectness steering (+0.20 vs +0.51). Not covered: the 70B probe model (the paper's strongest numbers), the ArmoRM reward claim (Figures A15–A16), the human expectation-gap study, and the steering-with-response (WR) columns of Table A8.

## Cross-model Extension

Not run. Candidate next steps are the 70B probe model and a non-Llama model with the same OSF labels and prompts.
