# Reasoning Models Know What's Important, and Encode It in Their Activations

## Sources

| Field | Value |
| :--- | :--- |
| Paper | [arXiv 2604.18307](https://arxiv.org/abs/2604.18307) (venue not confirmed; LaTeX source `arxiv_version.tex`, arXiv source tarball dated 12 Jun 2026) |
| Code | [technion-cs-nlp/reasoning-importance](https://github.com/technion-cs-nlp/reasoning-importance) |
| Commit | `ceeb7201b55858476a21e9e63e145ba2916ab159` (HEAD of `main`, 11 Jun 2026; no tags). Run 22–23 Dec 2026: DS-1.5B MATH-500 locally, eight more cells on a Vast.ai A100 80 GB |
| License | None stated (no LICENSE file; GitHub API `license: null`). We run the code but do not redistribute it |
| Data / weights | `results.tar.gz` (Git LFS at the commit above), 239,581,582 bytes, SHA-256 `914216c8ec86410cc3d47fb38a9db997b6b4cd441fd5996253d3556dea848e5f` (matches the LFS pointer). MATH-500: `HuggingFaceH4/MATH-500` (test). HARP: [aadityasingh/HARP](https://github.com/aadityasingh/HARP) @ `dac2734ff6443bcaf3bbdcb10f13cf21ae9729c2` (MIT; needed only to regenerate chains). Weights: DS-R1-Distill-Qwen-1.5B/7B/14B, Olmo-3-7B-Think, gpt-oss-20b (revisions listed under Run Log) |
| Activation cache | `hf://buckets/JinesisAutoInterp/generalizable-interpretability/reasoning-importance/baseline/<model-key>/public/cache/<dataset>[__noctx-leftpad]/` (public code; 15 caches including the left-pad diagnostics; `embeddings.pt` + JSON sidecar with SHA-256; one file per cache, not the per-layer layout). DS-1.5B MATH-500 SHA-256: `114db9e212de9912989a305ff4fab58675cac27827c22433b1eebef5d2ceb45e` (right padding), `4e63abd93d100d7e5d9d3ba28932e77a3d0dffc3f96995c588728a07441dc96c` (left padding) |
| Run entry points | Upstream `train_removability_classifier.py --only-statistics` (labels, all 10 model × dataset cells); upstream functions called by `scripts/reasoning_importance/run_probe_baseline.py` (activations + probes), driven on the GPU by `scripts/reasoning_importance/remote_driver.py`; upstream `tests/` (pytest) |

Registry: `data/upstream_repos.csv`.

**Status: baseline run, 9 of 10 model × dataset cells (gpt-oss HARP not run: budget). Verdict: Partial, with the headline replicated.** The full-context probe replicates in 8 of 9 cells within 2.6 pp. For the DeepSeek models, the paper's no-context baseline does not reproduce: it matches a left-padding slice bug that the released code hits under transformers 4.x with DeepSeek tokenizers. With correct padding, the context gain is 6–9 pp rather than about 23 pp.

The paper splits each greedy chain of thought into steps. It labels a step *removable* when a gradient-attribution-guided pruning pass can drop it and the shortened chain still yields the correct answer at high probability (sufficiency ≥ 0.8, attainability ≥ 0.8). It labels a step *non-removable* when it survives the final greedy pass. The central probing claim: a probe on the step's token-averaged residual activations, taken from all layers with the full preceding context, separates the two classes with ≥ 80% balanced accuracy on five reasoning models and two maths datasets. A context-free probe on the same step drops 10–20 points.

## Evaluation Protocol

| Item | Paper |
| :--- | :--- |
| Models | `openai/gpt-oss-20b`, `deepseek-ai/DeepSeek-R1-Distill-Qwen-{1.5B,7B,14B}`, `allenai/Olmo-3-7B-Think` |
| Data | HARP (difficulties 1–4; all 6 for GPT-OSS and DS-14) and MATH-500 (500 prompts); one greedy chain per prompt, ≤ 8,000 tokens |
| Labels | Removable = dropped in the threshold stage; non-removable = kept after the greedy stage; other steps unlabelled; prefix length 10–200 steps |
| Features | Residual stream `hidden_states[1..L]` (embeddings skipped), averaged over the step's tokens; full post-shortcut-removal chain as context (*context*) or the step alone, ≤ 512 tokens (*no context*) |
| Probe | LW-MLP: flatten (L, d) → Linear(L·d, 128) → ReLU → Linear(128, 1); Linear: layer- and token-averaged d → 1 |
| Training | AdamW lr 3e-4, wd 1e-4, batch 32, cosine schedule, 30 epochs, BCE with pos_weight |
| Evaluation | Classes balanced by down-sampling, 80/20 stratified split, seeds 42/43/44; metric = **best eval accuracy over the 30 epochs** (epoch selected on the evaluation split); mean ± population std over seeds |
| Primary target | Tables 2–3 (Fig. 2 activation bars): context LW-MLP h=128, context Linear, no-context LW-MLP h=128, for 5 models × 2 datasets (30 cells); Table 8 secondary (random-greedy labels) |

Targets: `data/results/reasoning-importance/baseline_targets.csv` (copied from `data/results/candidate-targets/reasoning-importance_targets.csv`, transcribed before any run).

## Release Audit

### What `results.tar.gz` contains

450 JSON files (2.83 GB unpacked), no tensors, under `results/<model>/` for all five models:

| Stage | Files per model | Present |
| :--- | :--- | :--- |
| 1 Generation | `<ds>_generations[_difficulty=k]_seed=42.json`: prompt, greedy chain, answer | Yes, both datasets |
| 2 Shortcut removal / segmentation | `<ds>_processed_sentences…json`: step texts, **token borders**, post-removal full prompt, sufficiency | Yes |
| 3 Pruning (label source) | `<ds>_attribution_pruning…json` (+ τ_suff/τ_atnb ablations on MATH-500), `llm_pruning`, `random_pruning`, `greedy_pruning` | Yes (some HARP difficulties missing for llm/random pruning of DS-1.5) |
| Labels | Derived on the fly by `removability_utils.extract_removable_nonremovable_entry_keys`; `sentence_removability_tags` is the LLM-judge evaluation subset | Rebuildable on CPU |
| 4 Activations | none | **No** |
| 4 Probes | No `.pt` weights; `classifiers/<ds>_classifier_experiment_scores.json` (per-seed best eval accuracy for 30 configs), `preds/` per-step predictions for the cross-model runs (h=1024), `cross-model-analysis/` | Scores only |

**Stages it lets us skip:** generation (stage 1), shortcut removal (2) and all pruning (3), which are the GPU-heavy parts (sufficiency evaluation resamples five completions per candidate prune). A rerun of the headline needs only one forward pass per labelled prompt (stage 4 activations) plus probe training. It cannot skip activation extraction: no activations or probe weights were released.

### Repository health check

| Check | Result | Evidence |
| :--- | :--- | :--- |
| Reachable and pinned | Pass | Public, not archived; `ceeb7201…` resolves; 11 commits, no tags; results tarball fetched via the LFS media URL at that commit |
| License | Fail | No LICENSE file; GitHub API `license: null`. Run, do not redistribute |
| Paper-to-code map | Partial | Tables 2–3 → `run_classifier_experiments.py` → `train_removability_classifier.py`; Fig. 3 cross-model → same runner (`--embed-model-id`); Table 8 (random-greedy labels): `extract_removable_nonremovable_entry_keys_from_random` is imported but never called, so **no entry point reproduces Table 8**. The released score keys (`ctx_alllyr_…`, `lwmlp_fh128_hd?`, plus last-layer `ctx_last_*` configs) come from an earlier runner than the released one, which emits `s42_ctx_lwmlp_phd128_lr…` and sweeps three LRs |
| Dependencies | Fail | No requirements, environment or lock file. Imports: torch, transformers, accelerate (`device_map="auto"`), scikit-learn, numpy, tqdm, datasets. All unpinned. Our env: Python 3.11, torch 2.16.0, transformers 5.27.1, scikit-learn 1.9.1, numpy 2.4.6, accelerate 1.16.0 |
| Model revisions | Partial | `consts.py` hard-codes cluster paths (`/mnt/nlp/models/…`). Snapshot hashes are given for gpt-oss-20b `ef533c92…` (HF head now `6cee5e81…`), DS-14B `1df85071…` (= HF head) and Olmo-3-7B-Think `7c991fde…` (HF head now `d97e442d…`). DS-1.5B and DS-7B are unpinned |
| Data | Partial | Generations, step texts, token borders and pruning results released for all 10 cells, and labels rebuild on CPU. **Defect:** the DS-1.5B MATH-500 generations file is named `math-500_generations_seed=42.json`, but all downstream keys reference `…_generations_difficulty=1_seed=42.json`, so the released loader yields **0 labelled entries**. Fixed by a renamed symlink (no code change). The released labels match the paper's prompt-count table (e.g. DS-1.5B MATH-500: 114 prompts pass the final filter = 114 entries in the released attribution file) |
| Released artifacts | Partial | Probe scores for all 30 configs × 3 seeds × 10 cells; no activations, no probe weights. Score files dated Mar 2026; label sources dated May 2026 (see below) |
| Seeds and determinism | Pass | `SEEDS=[42,43,44]` as in the paper; `set_deterministic` seeds python/numpy/torch and sets cuDNN deterministic. The no-context path iterates over a `set` of sentences, so batch composition depends on `PYTHONHASHSEED` (padding is right-sided and masked, so the effect is numerical only) |
| Code vs. paper | Partial | Hyper-parameters, architectures, token averaging, layer skipping and the "best epoch on eval" metric agree with App. B. Discrepancies: (1) epoch selection uses the evaluation split, with no separate validation split, so reported accuracies are optimistic maxima over 30 epochs; (2) CLI default `--probe-hidden-dim 4096`, while the paper's standard is 128; (3) the cross-model runs (Fig. 3) use h=1024, while the paper text implies the standard probe; (4) current runner sweeps lr ∈ {3e-5, 3e-4, 3e-3}, but the released scores and paper use only 3e-4; (5) six headline cells disagree with the released score file (next table); (6) the no-context path slices `[:seq_len]`, which assumes right padding, but DS tokenizers pad left under transformers 4.x (see Replication) |
| Known problems | Pass | 0 issues and 0 PRs (open or closed) as of 22 Dec 2026 |
| Smoke test | Pass | Upstream `pytest tests`: 123 passed, 10 skipped (CPU). Label stage runs on CPU for all 10 cells. Activation + probe stage runs end to end for DS-1.5B MATH-500 through the wrapper (all 20 configs × 3 seeds). Upstream `_cache_prompt_activations` holds every prompt's full (L+1, S, d) hidden states in RAM (≈ 37 GB for DS-1.5B MATH-500, ≈ 1 TB for DS-14B HARP), so it cannot run unchanged on large cells; the wrapper calls the same function one prompt at a time |

**Healthy enough to start:** yes (reachable and pinned; target maps to code; data obtainable; smoke test passes). The missing license and unpinned dependencies carry into comparability.

### Released-artifact diagnostic: score file vs. paper Tables 2–3

`scripts/reasoning_importance/compare_released_scores.py` → `data/results/reasoning-importance/released_scores_vs_paper.csv`. Across all 200 cells (20 configs × 5 models × 2 datasets), 194 match the released `classifier_experiment_scores.json` to the printed 0.1 pp (mean |Δ| 0.043 pp). The six exceptions all sit in the LW-MLP rows, five of them in the h=128 headline row:

| Dataset | Model | Config | Paper | Released file |
| :--- | :--- | :--- | ---: | ---: |
| HARP | DS-1.5 | ctx LW-MLP h=128 | 80.6 ± 1.1 | 79.9 ± 1.1 |
| HARP | Olmo3 | ctx LW-MLP h=128 | 81.6 ± 0.6 | 81.1 ± 0.6 |
| HARP | Olmo3 | ctx LW-MLP h=1024 | 81.1 ± 0.8 | 81.6 ± 0.8 |
| MATH-500 | DS-1.5 | ctx LW-MLP h=128 | 80.5 ± 0.9 | 79.5 ± 0.9 |
| MATH-500 | DS-14 | ctx LW-MLP h=128 | 80.5 ± 2.2 | 79.5 ± 5.2 |
| MATH-500 | Olmo3 | ctx LW-MLP h=128 | 82.8 ± 1.9 | 82.6 ± 1.9 |

In every mismatch the printed h=128 value is higher than the file's, and it is printed in bold as the column maximum. In the file, h=128 would not be the maximum in four of these five columns. The Olmo3 HARP h=128 and h=1024 values look swapped. The paper justifies choosing h=128 by its being best "across most model–dataset combinations". The released file supports that less strongly than the printed tables. We cannot tell whether the printed cells come from a later rerun that was not released, or are transcription errors.

### Released labels vs. released scores

`scripts/reasoning_importance/check_label_consistency.py` → `label_vs_score_consistency.csv`. Every released accuracy must be k / n_eval, with n_eval = ⌈0.2 · 2 · min class⌉. In **all 10 cells**, the n_eval implied by the score file differs from the n_eval implied by the released labels (e.g. DS-1.5B MATH-500: 207 vs. 305; DS-14B MATH-500: 96 vs. 348; Olmo3 HARP: 3,992 vs. 3,387). None of the released τ_suff/τ_atnb ablation files, with or without the 10–200 prefix filter, reproduces the score-file sizes (`label_variants.py`). **The label set behind Tables 2–3 is not in the release.** A rerun on the released labels therefore tests the released pipeline state (May 2026), not the exact data behind the printed numbers.

### Changes needed to execute

All upstream files are unmodified (`data/results/reasoning-importance/upstream_file_sha256.txt`; the run copy was verified against it).

1. Results overlay: symlink `math-500_generations_seed=42.json` as `math-500_generations_difficulty=1_seed=42.json` for DS-1.5B.
2. Model path: pass the HF snapshot path to `load_model` instead of the `/mnt/nlp/…` path from `consts.py`. A full `run_classifier_experiments.py` run would need `MODEL_NAME_TO_ID_PATH` edited, because the runner passes those paths explicitly.
3. Memory: call `_cache_prompt_activations` / `compute_activation_embeddings` one prompt at a time, and `compute_nocontext_embeddings` in chunks of 256 sentences. Only the token-averaged (L, d) step embedding is kept; Linear/MLP inputs are its `.mean(0)` (same op order as upstream).
4. Device: Apple-silicon MPS, bf16. CPU bf16 was about 27× slower. On 26 smoke-test steps, MPS vs. CPU embeddings agree to cosine ≥ 0.99998 (median per-layer relative error 0.4%).
5. RNG: the wrapper calls `set_deterministic(seed)` and `balance_and_split` exactly as `main()` does, then builds the probe without loading the model in between. The probe's initial weights match upstream only if model loading consumes no torch RNG (not verified).

Token borders reproduce exactly: all 2,215 labelled DS-1.5B MATH-500 steps decode to their sentence text with the HF tokenizer (`check_token_borders.py`); padding side is right, as the cache code assumes.

## Replication

Comparability: **regenerated activations on released labels**, which are not the label set behind the paper's numbers (see above). Library versions are unpinned (torch 2.16.0, transformers 5.27.1). gpt-oss-20b was run in bf16 (MXFP4 dequantised on an A100), not its native MXFP4. Code path, hyper-parameters, seeds and metric are the same as upstream.

**Runs.** DS-1.5B MATH-500 ran locally (Apple M5, bf16) with all 20 Table 3 configs. The other eight cells ran on one Vast.ai A100 80 GB PCIe (22–23 Dec 2026, about 4.7 h, about $5.0 at $1.07/h) with the three primary configs. For every DS model, the no-context embeddings were also extracted with left padding as a labelled diagnostic. **gpt-oss-20b HARP was not run.** Its context extraction took about 1.5 s per prompt, which would have pushed the no-context pass over the $7 budget, so I stopped it at 941 of 1,884 prompts and dropped the cell.

Paper / **rerun mean ± sd over seeds 42–44** (Δ vs. paper), best eval accuracy over 30 epochs, %:

| Dataset | Model | Context LW-MLP h=128 (headline) | Context Linear | No context LW-MLP h=128 | No context, left-pad diagnostic | n_eval |
| :--- | :--- | :--- | :--- | :--- | :--- | ---: |
| HARP | GPT-OSS | not run | not run | not run | n/a | – |
| HARP | DS-1.5 | 80.6 / **79.3 ± 0.3** (−1.3) | 75.6 / **75.6 ± 0.7** (+0.0) | 56.7 / **71.6 ± 1.0** (+14.9) | 58.3 ± 0.9 (+1.6) | 2868 |
| HARP | DS-7 | 82.5 / **80.2 ± 0.2** (−2.4) | 77.8 / **77.6 ± 0.1** (−0.2) | 57.3 / **72.6 ± 0.4** (+15.3) | 58.9 ± 0.2 (+1.6) | 2806 |
| HARP | DS-14 | 82.5 / **81.6 ± 0.8** (−0.9) | 77.6 / **78.8 ± 0.2** (+1.2) | 72.7 / **72.3 ± 0.2** (−0.4) | 55.3 ± 2.9 (−17.4) | 4159 |
| HARP | Olmo3 | 81.6 / **79.0 ± 0.3** (−2.6) | 75.0 / **75.3 ± 0.4** (+0.3) | 70.5 / **70.5 ± 0.2** (+0.0) | n/a | 3387 |
| MATH-500 | GPT-OSS | 83.8 / **77.0 ± 3.3** (−6.8) | 78.0 / **76.5 ± 0.8** (−1.6) | 75.6 / **70.4 ± 4.1** (−5.2) | n/a | 467 |
| MATH-500 | DS-1.5 | 80.5 / **80.9 ± 1.5** (+0.4) | 75.8 / **75.8 ± 1.0** (+0.1) | 57.6 / **74.3 ± 0.7** (+16.7) | 60.9 ± 1.7 (+3.3) | 305 |
| MATH-500 | DS-7 | 83.5 / **84.5 ± 1.2** (+1.1) | 82.9 / **82.6 ± 1.4** (−0.3) | 60.3 / **75.4 ± 2.0** (+15.1) | 58.4 ± 4.9 (−1.9) | 384 |
| MATH-500 | DS-14 | 80.5 / **80.8 ± 1.0** (+0.3) | 74.0 / **78.8 ± 0.7** (+4.8) | 61.5 / **74.4 ± 3.5** (+12.9) | 57.0 ± 5.1 (−4.5) | 348 |
| MATH-500 | Olmo3 | 82.8 / **81.0 ± 0.8** (−1.8) | 78.3 / **77.0 ± 0.6** (−1.2) | 72.3 / **74.2 ± 0.9** (+1.9) | n/a | 443 |

Files in `data/results/reasoning-importance/`:
- `primary_cells.csv`: long format, groups Baseline and Diagnostic, with the released-file value.
- `baseline_replication_all.csv`, `baseline_seeds_all.csv`, `diagnostic_leftpad_noctx_all.csv`.
- `gpu_run/`: raw per-seed CSVs, `driver.log` and the cache sidecars.
- All 20 DS-1.5B MATH-500 configs: `baseline_replication_DS-1.5_math-500.csv` and `figures/reasoning-importance/ds15_math500_all_configs.png`.

- **Headline, context LW-MLP h=128 (9 cells).** Mean |Δ| is 1.9 pp, and all eight non-gpt-oss cells are within 2.6 pp. The worst cell is **gpt-oss MATH-500 at −6.8**: one seed collapses (72.4 vs. 79.4 and 79.2), and its probe spends several epochs predicting a single class. A plausible cause is the bf16-dequantised run, since the paper ran gpt-oss in its native dtype. The four HARP cells come out 0.9–2.6 pp below the paper. For DS-1.5 and Olmo3, the paper's HARP h=128 values are themselves above the released score file (see the released-artifact diagnostic).
- **Context Linear (9 cells).** Mean |Δ| is 1.1 pp. The worst cell is DS-14 MATH-500 at +4.8; the paper's value there has a large sd (74.0 ± 3.1).
- **No context LW-MLP h=128 (9 cells).** The rerun is far above the paper on five of six DS cells (+12.9 to +16.7 pp). It matches on DS-14 HARP (−0.4) and Olmo3 (0.0 and +1.9), and is noisy on gpt-oss MATH-500 (−5.2).

![Paper vs replication](../figures/reasoning-importance/paper_vs_replication.png)

### Diagnostic: the no-context gap is a tokenizer-padding artifact

The no-context path encodes steps in batches of 32 with `padding=True` and keeps `hidden_states[:, j, :seq_len]`, which is correct only for right padding. All three DS-R1-Distill tokenizers declare `tokenizer_class: LlamaTokenizerFast` with no `padding_side`. Under transformers 4.57.6 that class pads **left** (checked: attention mask `[[1,1,1],[0,0,1]]`); under transformers 5.27.1 the same files load as `Qwen2Tokenizer` and pad right. Olmo-3 (`GPT2Tokenizer`) and gpt-oss (`PreTrainedTokenizerFast`) pad right in both versions. With left padding, each shorter step's "token average" includes pad positions and drops its last tokens. The context path runs at batch size 1, so it is unaffected.

The left-pad re-extraction (no other change) reproduces the paper's no-context value on five of the six DS cells: Δ +1.6, +1.6, +3.3, −1.9 and −4.5 pp, against +12.9 to +16.7 with right padding. The sixth cell, DS-14 HARP, goes the other way: the paper's 72.7 matches right padding (72.3), and left padding gives 55.3. So the paper's DS-14 HARP no-context run appears to have used right padding, presumably under a different library or tokenizer state from the other DS runs. The models whose tokenizers always pad right (Olmo-3, gpt-oss) reproduce the paper's no-context numbers without any change. All three observations are what the padding explanation predicts. The transformers versions the authors used are not recorded anywhere in the repository, so this cannot be confirmed directly.

Consequence for the paper's claim. With correct padding, adding context gains **6–9 pp** for the DS models (DS-1.5: 7.7 / 6.6; DS-7: 7.6 / 9.1; DS-14: 9.3 / 6.4 on HARP / MATH-500), **8.5 / 6.8 pp for Olmo3** and **6.6 pp for gpt-oss MATH-500**. Table 3 implies about 23 pp for DS-1.5 and DS-7. Context helps in every cell, so the direction of the claim holds. Its stated size ("10–20%", §4.2) is not reached in any rerun cell; the closest is DS-14 HARP at 9.3 pp.

**Verdict: Partial, with the headline replicated.**
- **Headline reproduces.** Full-context activation probes separate removable from non-removable steps at about 80% in 8 of 9 run cells, within 2.6 pp (mean |Δ| 1.9 pp on the headline row, 1.1 pp on the linear row). This uses the authors' code on their released labels.
- **gpt-oss.** MATH-500 is 6.8 pp low, with one unstable seed, possibly a precision difference. HARP was not run (budget).
- **No-context comparison does not reproduce for the DeepSeek models.** Their printed no-context numbers match a left-padding slice bug that the released code hits under transformers 4.x for DeepSeek tokenizers. With correct padding, the context gain shrinks from about 23 pp to 6–9 pp.
- **Not covered:** gpt-oss HARP; the 17 architecture-search rows outside DS-1.5B MATH-500; Fig. 3 (cross-model); Table 8 (no entry point); the LLM-judge and text baselines.
- **Label caveat.** The label set behind the printed tables is not in the release, so every comparison is against a regenerated label state, not a bit-exact rerun.

## Cross-model Extension

Not run. The plan is below.

## Run Log and Remaining Plan

| Cell | Hardware | Extraction time | Probe training | Bucket |
| :--- | :--- | :--- | :--- | :--- |
| DS-1.5 MATH-500 | Apple M5 (local) | ctx 216 s, no-ctx 472 s, left-pad 71 s | CPU, 20 configs | pushed |
| DS-7 MATH-500 / HARP | A100 80 GB | 82 s + 28 s / 442 s + 114 s (ctx + no-ctx, left-pad) | 3 + 2 configs | pushed |
| Olmo3 MATH-500 / HARP | A100 80 GB | 154 s / 948 s | 3 configs | pushed |
| DS-1.5 HARP | A100 80 GB | 161 s + 48 s | 3 + 2 configs | pushed |
| DS-14 MATH-500 / HARP | A100 80 GB | 117 s + 32 s / 1259 s + 351 s | 3 + 2 configs (HARP: 64 min) | pushed |
| gpt-oss MATH-500 | A100 80 GB | 982 s (bf16, dequantised) | 3 configs | pushed |
| gpt-oss HARP | A100 80 GB | stopped at 941 / 1,884 prompts | – | – |

**Bucket caches.**
- **Location:** `hf://buckets/JinesisAutoInterp/generalizable-interpretability/reasoning-importance/baseline/<model-key>/public/cache/<dataset>[__noctx-leftpad]/`.
- **Contents:** `embeddings.pt` is a dict with `keys` = (entry_key, sentence_idx) and `ctx`/`noctx` = (N, L, d) bf16, token-averaged, layers 1..L. It comes with an `embeddings.json` sidecar (model id and revision, upstream commit, dtype, padding side, SHA-256).
- **Layout deviation:** one file per cache, not the per-layer layout of spec §2.7.
- **Process:** each push did a dry-run first and never used `--delete`. The driver is `scripts/reasoning_importance/remote_driver.py`. The machine was terminated after the outputs were collected.

Revisions used:
- DS-7B `916b56a44061fd5cd7d6a8fb632557ed4f724f60`
- DS-14B `1df8507178afcc1bef68cd8c393f61a886323761` (the authors' pin)
- Olmo-3-7B-Think `7c991fde2671813ab41745054310f60a610b0fac` (the authors' pin)
- gpt-oss-20b `ef533c924d202f1bffdd43e1f0593ad7d42484d6` (the authors' pin)
- DS-1.5B `ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562`

**Remaining:**

1. **gpt-oss HARP.** About 2.5–3 h on an A100 at the observed rate (the no-context pass is the slow part), or less on an H100, where native MXFP4 would also remove the precision caveat. About $3–6.
2. **gpt-oss MATH-500 on an H100 in native MXFP4,** to test whether the −6.8 pp headline gap is a precision effect. About 0.5 h.
3. **Fig. 3 cross-model and Table 8.** Optional.

### Cross-model extension panel

**Approach:** teacher-forced, so labels stay fixed. Reuse each source model's released chains and labels, and extract activations from the new model with the authors' cross-model path (`--embed-model-id`, `fix_token_borders`). Only the model changes; probe, hyper-parameters, splits and metric stay fixed.

**Panel:** following the project's recent extensions, **Qwen3-8B** (thinking mode) and **Gemma-4-12B-it**, on labels from DS-7B and Olmo-3. Report no-context with both padding sides. Both models fit an A100 80 GB; about 1 h and $1–2.

**Out of scope:** on-policy relabelling, which costs tens of GPU-hours per model. OLMo-2 and Mistral are reserved holdouts and are not used.

**Selection caveat:** the metric picks the best epoch on the evaluation split, so every number here, the paper's included, is an exploratory maximum.
