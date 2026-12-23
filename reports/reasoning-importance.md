# Reasoning Models Know What's Important, and Encode It in Their Activations

## Sources

| Field | Value |
| :--- | :--- |
| Paper | [arXiv 2604.18307](https://arxiv.org/abs/2604.18307) (venue not confirmed; LaTeX source `arxiv_version.tex`, arXiv source tarball dated 12 Jun 2026) |
| Code | [technion-cs-nlp/reasoning-importance](https://github.com/technion-cs-nlp/reasoning-importance) |
| Commit | `ceeb7201b55858476a21e9e63e145ba2916ab159` (HEAD of `main`, 11 Jun 2026; no tags). Run locally 22 Dec 2026, DS-1.5B MATH-500 only |
| License | None stated (no LICENSE file; GitHub API `license: null`). We run the code but do not redistribute it |
| Data / weights | `results.tar.gz` (Git LFS at the commit above), 239,581,582 bytes, SHA-256 `914216c8ec86410cc3d47fb38a9db997b6b4cd441fd5996253d3556dea848e5f` (matches the LFS pointer). MATH-500: `HuggingFaceH4/MATH-500` (test). HARP: [aadityasingh/HARP](https://github.com/aadityasingh/HARP) @ `dac2734ff6443bcaf3bbdcb10f13cf21ae9729c2` (MIT; needed only to regenerate chains). Weights: `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` @ `ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562` |
| Activation cache | DS-1.5B MATH-500, public code: `embeddings.pt` (context + no-context, (2215, 28, 1536) bf16 each), SHA-256 `114db9e212de9912989a305ff4fab58675cac27827c22433b1eebef5d2ceb45e`; left-padding diagnostic `4e63abd93d100d7e5d9d3ba28932e77a3d0dffc3f96995c588728a07441dc96c`. Staged locally under `external/reasoning-importance-cache/`; **not yet pushed** to `hf://buckets/JinesisAutoInterp/generalizable-interpretability/reasoning-importance/baseline/deepseek-r1-distill-qwen-1.5b/public/` (not yet converted to the per-layer layout) |
| Run entry points | Upstream `train_removability_classifier.py --only-statistics` (labels, all 10 model × dataset cells); upstream functions called by `scripts/reasoning_importance/run_probe_baseline.py` (activations + probes, DS-1.5B MATH-500); upstream `tests/` (pytest) |

Registry: `data/upstream_repos.csv`.

**Status: draft. Release audit done; one baseline cell (DS-1.5B MATH-500) run locally; the GPU baseline for the other nine cells is pending.** Headline: the full-context probe reproduces in that cell (80.9 vs. 80.5). The paper's no-context baseline does not: it is ≈ 15 pp higher once a left-padding slice error, which the authors' code hits under transformers 4.x with DeepSeek tokenizers, is avoided.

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

Comparability: **regenerated activations on released labels, with a label set that differs from the one behind the paper's numbers** (see above), plus a different backend (MPS bf16) and unpinned library versions. Same code path, hyper-parameters, seeds and metric.

DS-R1-Distill-Qwen-1.5B, MATH-500: 1,454 removable / 761 non-removable labelled steps over 105 prompts. Balanced to 761 per class, the split is 1,217 train / 305 eval. Activations were extracted on a local Apple M5 GPU in bf16 (context 216 s, no context 472 s), and probes trained on CPU. Primary cells:

| Config (paper row) | Paper | Released file | Rerun (mean ± sd, 3 seeds) | Δ vs paper |
| :--- | ---: | ---: | ---: | ---: |
| Context, LW-MLP h=128 (headline) | 80.5 ± 0.9 | 79.5 | **80.9 ± 1.5** | +0.4 |
| Context, Linear | 75.8 ± 3.8 | 75.8 | **75.8 ± 1.0** | +0.1 |
| No context, LW-MLP h=128 | 57.6 ± 2.6 | 57.6 | **74.3 ± 0.7** | **+16.7** |

All 20 Table 3 configs: `data/results/reasoning-importance/baseline_replication_DS-1.5_math-500.csv` (per seed: `baseline_seeds_DS-1.5_math-500.csv`). Over the 10 **context** configs, mean |Δ| is 1.6 pp; the largest gap is MLP h=128 L=5 (+6.7; paper 72.6 ± 3.4), and the five LW-MLP/LW-Linear cells are all within 1.3 pp. Over the 10 **no-context** configs, the rerun is +7 to +17 pp above the paper (mean +14.1 pp). One LW-MLP h=16 no-context seed (42) never left 50%, a dead-ReLU start, which inflates that row's sd.

![Paper vs replication](../figures/reasoning-importance/paper_vs_replication.png)

### Diagnostic: the no-context gap is a padding artifact in this cell

The no-context path encodes steps in batches of 32 with `padding=True` and keeps `hidden_states[:, j, :seq_len]`, which is correct only for right padding. All three DS-R1-Distill tokenizers declare `tokenizer_class: LlamaTokenizerFast` with no `padding_side`. Under transformers 4.57.6 that class pads **left** (checked: attention mask `[[1,1,1],[0,0,1]]`); under transformers 5.27.1 the same files load as `Qwen2Tokenizer` and pad right. Olmo-3 (`GPT2Tokenizer`) and gpt-oss (`PreTrainedTokenizerFast`) are unaffected. With left padding, each shorter step's "token average" includes pad positions and drops its last tokens.

Re-extracting the no-context embeddings with `padding_side="left"`, everything else unchanged (`diagnostic_leftpad_noctx_DS-1.5_math-500.csv`), lands on the paper. Over the 10 no-context configs, mean |Δ| is 1.8 pp, and LW-MLP h=128 gives **60.9 ± 1.7 vs. 57.6 ± 2.6**. With the right padding the code assumes, the no-context probe reaches 74.3%, so the context gain in this cell is about **6.6 pp, not the ≈ 23 pp implied by Table 3**.

This is direct evidence for one model and one dataset only. Two points make the padding explanation plausible for the paper's other DS cells: the paper's no-context accuracies for DS-1.5 and DS-7 sit at 56–60% on both datasets, while Olmo-3 and GPT-OSS reach 69–76%. DS-14 does not fit cleanly (72.7 on HARP, 61.5 on MATH-500). We did not check the transformers version the authors used; it is not recorded anywhere in the repository.

**Verdict: Partial (one of ten model × dataset cells run).** On DS-1.5B MATH-500, the headline full-context activation probe reproduces (80.9 vs. 80.5, and 75.8 vs. 75.8 for the linear probe), on the released labels with the authors' code. The paper's context-vs-no-context comparison does **not** reproduce as printed: the no-context baseline is about 15 pp higher with correct padding. We could reproduce the printed numbers only by left-padding, which is what the authors' code produces under transformers 4.x for DS tokenizers. The claim "removing context costs 10–20 points" should be treated as unverified for the DS models until the GPU rerun covers them. The other nine cells, Fig. 3 and Table 8 are not covered.

## Cross-model Extension

Not run. Plan below; any extension run is subject to the label-provenance caveat above.

## GPU Run Plan

### What must be regenerated

Only stage 4. Labels, chains and token borders come from `results.tar.gz`, so no generation, sufficiency resampling or pruning reruns are needed. Per cell: one forward pass with `output_hidden_states=True` over each labelled prompt (context), plus one per labelled step (no context, ≤ 512 tokens), then probe training on the cached (N, L, d) embeddings.

| Model | Weights (bf16) | MATH-500 prompts / tokens | HARP prompts / tokens | ctx cache, HARP (N × L × d, bf16) |
| :--- | ---: | ---: | ---: | ---: |
| DS-1.5B | 3.6 GB | 105 / 0.17 M | 683 / 1.34 M | 17.3 k × 28 × 1536 ≈ 1.5 GB |
| DS-7B | 15.2 GB | 102 / 0.19 M | 791 / 1.64 M | 18.5 k × 28 × 3584 ≈ 3.7 GB |
| DS-14B | 29.5 GB | 99 / 0.18 M | 880 / 2.00 M | 27.0 k × 48 × 5120 ≈ 13.3 GB |
| Olmo-3-7B-Think | 14.6 GB | 142 / 0.43 M | 864 / 2.87 M | 29.2 k × 32 × 4096 ≈ 7.6 GB |
| gpt-oss-20b | 13.8 GB MXFP4 (≈ 42 GB if dequantised) | 149 / 0.20 M | 1,884 / 3.36 M | 65.1 k × 24 × 2880 ≈ 9.0 GB |

Token counts are the post-shortcut-removal prompt lengths (`prompt_stats.py`). Locally, DS-1.5B MATH-500 took 3.6 min (context) + 7.9 min (no context) on an Apple M5 GPU.

### Hardware and cost

- **One A100 80 GB** (Vast.ai via the remote-kernels plugin; verified hosts at $0.87–1.10/h on 22 Dec 2026, ≥ 250 GB disk) runs every model sequentially in bf16. DS-14B (29.5 GB) and gpt-oss-20b (MXFP4 kernels need Hopper; on an A100, transformers dequantises to bf16, ≈ 42 GB) need ≥ 48 GB, ideally 80 GB. The paper used `dtype=None` for gpt-oss, i.e. the checkpoint's native format, so an **H100 80 GB** is the exact-precision option for gpt-oss (≈ $2/h).
- Estimate: ≈ 12.4 M context tokens in total. Forward-only at a conservative 3–8 k tokens/s (HF eager, batch 1, hidden states returned) gives ≈ 1–1.5 h. Add ≈ 1 h of probe training (three primary configs × 3 seeds × 9 cells; the full 20-config sweep including h=4096 on DS-14B HARP, a ≈ 1 B-parameter probe, adds ≈ 1 h) and ≈ 0.5 h of weight downloads and setup. **≈ 3–4 GPU-hours ≈ $4–5 on an A100 80 GB, or ≈ $8 with an H100 for gpt-oss; budget cap $15.**
- Host RAM ≥ 64 GB (the DS-14B HARP cache is 13 GB in bf16 plus float copies during training).

### Staged path

1. **Stage A (local, done):** DS-1.5B MATH-500, all 20 configs × 3 seeds.
2. **Stage B (A100, ~1 h):** extract no-context embeddings with **both** right padding (correct) and left padding (paper-equivalent) for every DS model, so both numbers are reported. Models: DS-7B and Olmo-3-7B-Think on MATH-500, then DS-1.5B HARP. Gate: context LW-MLP h=128 within ≈ 2 pp of the score file's value. Compare against the file rather than the paper, given the h=128 discrepancies.
3. **Stage C (~2 h):** DS-14B and gpt-oss-20b on both datasets, then DS-7B and Olmo HARP. Push each cache to the bucket before stopping the machine.
4. **Stage D (optional):** Fig. 3 cross-model (authors' `--embed-model-id` path with `fix_token_borders`; h=1024 as in the code). Table 8 needs a small wrapper, because no entry point calls the random-greedy label function.

Commands per cell (from the repo root of the hashed copy, with the results overlay):

```bash
python -I scripts/reasoning_importance/run_probe_baseline.py extract --run-dir <run> \
  --model-name DeepSeek-R1-Distill-Qwen-7B --dataset math-500 \
  --model-path <hf-snapshot@916b56a4…> --out <cache>/DeepSeek-R1-Distill-Qwen-7B/math-500 --device cuda
python -I scripts/reasoning_importance/run_probe_baseline.py train --run-dir <run> \
  --model-name DeepSeek-R1-Distill-Qwen-7B --dataset math-500 \
  --emb <cache>/DeepSeek-R1-Distill-Qwen-7B/math-500 --out data/results/reasoning-importance/baseline_DS-7_math-500.csv
```

### Cross-model extension panel (after the baseline)

Teacher-forced, so labels stay fixed: reuse each source model's released chains and labels, and extract activations from the new model with the authors' cross-model path (`--embed-model-id`, `fix_token_borders`). Only the model changes; probe, hyper-parameters, splits and metric stay fixed. Panel, following the project's recent extensions: **Qwen3-8B** (thinking mode; same family as the DS distills' Qwen2.5 base) and **Gemma-4-12B-it**, on labels from DS-7B and Olmo-3 (one Qwen-family and one non-Qwen source). Both fit an A100 80 GB; ≈ 1 h and ≈ $1–2 extra. On-policy relabelling (regenerating and re-pruning with each new model) is out of scope: it needs the full sufficiency-resampling pipeline, which is tens of GPU-hours per model. OLMo-2 and Mistral are reserved holdouts and are not used. Selection caveat: the metric picks the best epoch on the evaluation split, so every extension number is an exploratory maximum.
