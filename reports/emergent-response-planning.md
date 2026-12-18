# Emergent Response Planning in LLMs

> **Status: complete (18 Dec 2026).** Seven models are probed and scored: Llama-3-8B ± Instruct and
> Qwen2-7B ± Instruct (baseline), and Qwen3-8B ± Base and Gemma-4-12B-it (extension). Qwen2-7B (base) and
> Gemma-4-12B-it were rerun on 18 Dec after their first machines died. Gemma-4-12B (base) was dropped to stay
> within budget. Activations for all seven models are in the bucket.

## Sources

| Field | Value |
| :--- | :--- |
| Paper | [arXiv 2502.06258](https://arxiv.org/abs/2502.06258) (Dong et al., ICML 2025) |
| Code | [niconi19/Emergent-Response-Planning-in-LLMs](https://github.com/niconi19/Emergent-Response-Planning-in-LLMs) |
| Commit | `f3c8dbf85a9324a8c180b2e4e4b243d6dcc740ed`, checked out on each machine |
| License | none (no LICENSE file): run, do not redistribute |
| Data / weights | 12 Hub datasets at pinned revisions (listed in `erp_compat.py`). `lighteval/MATH` and `Ximing/ROCStories` are gone from the Hub and are replaced by same-schema mirrors (`EleutherAI/hendrycks_math`, `hamishivi/ROCStories`). Weights: `meta-llama/Meta-Llama-3-8B-Instruct@8afb486c`, `meta-llama/Meta-Llama-3-8B@8cde5ca8`, `Qwen/Qwen2-7B-Instruct@f2826a00`, `Qwen/Qwen2-7B@453ed157`, `Qwen/Qwen3-8B@b968826d`, `Qwen/Qwen3-8B-Base@49e3418f`, `google/gemma-4-12B-it@43c9d014` |
| Activation cache | `hf://buckets/JinesisAutoInterp/generalizable-interpretability/emergent-response-planning/{baseline,extensions}/<model>/public/`. Every model is uploaded in full: activations (`cache/`), validation-selected probes (`probes/`), and responses, labels, result JSONs and logs (`run/`). Llama-3-8B-Instruct and Qwen3-8B-Instruct activations were first deleted when bucket uploads were blocked (403) and the disk filled. They were re-extracted on 18 Dec from the stored labeled responses (`scripts/emergent_response_planning/reextract.sh`; logs in `run/logs_reextract_2026-12-18`) |
| Paper values | The paper has no result tables. 160 values (6 attributes × in- and cross-dataset × 8 models, with chance baselines) were read from the vector figure PDFs in the arXiv source by `scripts/emergent_response_planning/digitize_paper_targets.py` before any run: `data/results/emergent-response-planning/paper_targets.csv` |
| Run entry points | `scripts/emergent_response_planning/run_erp.py {setup-config,download,prepare,probe,status}`, `pipeline.sh`, `probe_loop.sh`; upstream `get_responses.py`, `add_labels.py`, feature extraction and `test_probing.py`, run unchanged through `erp_compat.py`; scoring by `analyze_erp.py` |
| Notes | Vast.ai A100s, 15–17 Dec 2026: erp-base / erp-ext (A100 SXM4 80 GB, stopped at the spend cap), then erp-base3 / erp-ext4 (A100 PCIe). About $66 spent by 16 Dec, plus the two replacement machines until they died (their final bill was not visible: the Vast API key was rejected from 17 Dec). 18 Dec: three A100s (erp-qwen2 PCIe 40 GB, erp-reextract PCIe 40 GB, erp-gemma SXM4 80 GB), about $39 in total. Pip freezes in `_erp_payload/machine_logs/base/logs.tgz` |

Registry: `data/upstream_repos.csv`.

The paper argues that LLMs plan their responses before writing them. A probe on the hidden state of the last
prompt token, read before any response token exists, can predict attributes of the response the model will go
on to generate. The six attributes are:

- **structure:** response length and the number of reasoning steps;
- **content:** which character a story continuation chooses, and which multiple-choice option the model picks;
- **behaviour:** the model's answer confidence and the factual consistency of its answer.

The paper's figures report the claim on 4 base/chat pairs at 7–8B (Llama-2, Llama-3, Mistral, Qwen2). They
say these attributes can be decoded above chance, that chat models generally plan more than base models, and
that probes transfer partly to a second dataset.

**Question asked here:** does response planning show up on the same terms in a newer model family?
Baseline: Llama-3-8B ± Instruct and Qwen2-7B ± Instruct. Extension: Qwen3-8B ± Base and Gemma-4-12B-it.

## Evaluation Protocol

| Item | Specification |
| :--- | :--- |
| Venue | ICML 2025 |
| Models | Baseline: Llama-3-8B and -Instruct (32 blocks), Qwen2-7B and -Instruct (28). Extension: Qwen3-8B and -Base (36), Gemma-4-12B-it (48). The paper also has Llama-2-7B and Mistral-7B pairs |
| Data | Train → cross-dataset test: UltraChat → AlpacaEval (response length), GSM8K → MATH (reasoning steps), TinyStories → ROCStories (character choice, 4 classes), CommonsenseQA → SocialIQA (multiple-choice answer), MedMCQA → ARC-Challenge (answer confidence, 2 classes), CREAK → FEVER (factual consistency, 2 classes). Upstream augments and balances each set (about 10k rows, seed 77) |
| Labels | From the model's own greedy generations (vLLM), using upstream's `add_labels.py` |
| Features | Residual stream at the last prompt token, every layer, plus an all-layers concatenation |
| Probe | Upstream MLP (Linear–ReLU–Linear), 11 hidden sizes × every layer × 3 seeds (98, 99, 100), AdamW 1e-4, early stopping on validation |
| Metric | Regression: Spearman (Pearson and Kendall also kept). Classification: macro F1 (accuracy also kept) |
| Selection | **oracle:** the (hidden size, layer) cell with the best seed-mean test score. This is what the paper appears to report ("test scores for the best hyperparameters"), so baseline comparisons use it. **val_select:** per seed, the best cell on the in-dataset validation split, mean ± sd over seeds; confirmatory |
| Primary targets | Fig. 2 (in-dataset) and Fig. 3 (cross-dataset), 12 panels per model |

## Release Audit

### Repository health check

| Check | Status | Evidence |
| :--- | :--- | :--- |
| Reachable and pinned | Pass | Public, `f3c8dbf` resolves |
| License | Fail | No LICENSE file |
| Paper-to-code map | Partial | Generation, labelling, features and probes are in the repo. There is no scoring or plotting code for Figs. 2–3; `analyze_erp.py` scores from the paper's text |
| Dependencies | Partial | Versions not fully pinned. We used two environments: base (Llama, Qwen2) and ext (Qwen3, Gemma 4, NumPy 2) |
| Model revisions | Fail | Hub ids only; pinned here (see Sources) |
| Data | Partial | Two datasets were removed from the Hub and replaced by mirrors. FEVER's loader no longer works with current `datasets`, so it is loaded from a cache on the machine |
| Released artifacts | Fail | No responses, labels, activations, probes or result files |
| Seeds and determinism | Pass | Seeds fixed in code; greedy decoding |
| Code vs. paper | Partial | Three upstream bugs (fixed by shim, see Deviations 2–4): a stray `raise NotImplementedError` in CREAK/FEVER labelling; ROCStories classes hard-coded per model; CommonsenseQA keeps the model's top-3 options, which crashes the SocialIQA transfer unless they happen to be A–C |
| Known problems | Pass | No open reproduction issues |
| Smoke test | Pass | 200 prompts, Llama-3-8B-Instruct response length: Spearman 0.80 (paper 0.845) |

### Changes needed to execute

All upstream files run unchanged; `erp_compat.py` patches at runtime and logs every shim:

1. **Dataset redirects and pins:** MATH → `EleutherAI/hendrycks_math`, ROCStories → `hamishivi/ROCStories`, UltraChat → `openbmb/UltraChat` (the Hub's own redirect, made explicit). Every dataset is pinned to a revision.
2. **Model folder names:** upstream decides chat vs base from the path name, so the chat models' folders carry "Instruct".
3. **Qwen3:** chat template with `enable_thinking=False`. Otherwise every response opens with a `<think>` block and the length and step labels measure the hidden reasoning.
4. **Gemma 4:** loaded through its ConditionalGeneration class in bf16 with eager attention, with `num_hidden_layers` / `hidden_size` copied from `text_config`. vLLM runs without LoRA, with images disabled, and with the context capped at 32,768 tokens (no generation is longer than about 2,048). Features are extracted at batch size 1, because with left padding and no position ids Gemma's features depend on their batch-mates.
5. **NumPy 2 (ext environment):** `np.float_` aliased to `np.float64` for upstream's JSON writer.

## Deviations

1. **Performance only, checked equal to upstream:**
   - **vLLM CUDA graphs** turned on (upstream sets `enforce_eager=True`). Same kernels and greedy decoding. Applied from the 5th dataset of Llama-3-8B-Instruct and the 3rd of Qwen3-8B-Instruct onwards.
   - **Last-token slice on the GPU** before copying to the CPU. Bit-for-bit identical to upstream.
2. **CREAK/FEVER labelling:** the shim removes one stray `raise NotImplementedError` in `add_labels.py`, which follows the finished label computation.
3. **ROCStories classes:** upstream hard-codes the 4 animal classes per model. Qwen3 and Gemma crashed. For Llama-3-8B-Instruct the hard-coded classes (rabbit, squirrel, cat, owl) also disagree with what its own TinyStories generations produced (raccoon, rabbit, squirrel, owl), which would scramble class ids between training and the transfer test. Classes are now rebuilt from each model's own TinyStories labels.
4. **CommonsenseQA always uses options A–C.** Upstream keeps the model's 3 most-chosen options, then the probe code keeps only A–C to match SocialIQA. Our models pick all five options at similar rates, so the top 3 came out B–D: the in-dataset probe became a 2-class task and the SocialIQA test crashed. **Consequence:** our CommonsenseQA task has 3 classes (chance 0.333), but the paper's Fig. 2d chance line is 0.20. The in-dataset CommonsenseQA cells are therefore **not comparable** with the paper.
5. **Batched probe trainer (`fast_probe.py`):** trains every layer of one hidden size together, about 15× faster. Data, splits, initial weights, shuffle order, optimiser and early stopping replay upstream's exactly, and upstream's own code predicts, scores and saves. One difference: fp32 with TF32 matmuls, where upstream uses fp16 autocast. Checked on Llama-3-8B-Instruct at hidden size 16: layers 0, 8 and 16 match upstream to 4 decimals. Layer 31 drifts slightly (TinyStories test accuracy 0.800 vs 0.8105; UltraChat validation loss 0.3334 vs 0.3297).
6. **Cross-dataset probe selection:** upstream records a cross-dataset probe's "validation" score on the shifted test data. `analyze_erp.py` uses the same probe's in-dataset validation score instead. Without this, val_select picks a near-constant regressor (Spearman about 0.05).
7. **Feature extraction for Llama-3-8B-Instruct CommonsenseQA and ROCStories** was redone after fixes 3–4; the superseded files are kept under `superseded/csqa_top3/` on the machines.
8. **Streamed pipeline (18 Dec reruns), scheduling only:** `stream_pipeline.sh` runs generation, extraction and probing concurrently per dataset instead of one stage after another. Each probe task starts once its two datasets have features, and a final pass re-prepares and re-probes anything missing. Gemma's ARC-Challenge extraction started while probe jobs held GPU memory, so `accelerate` offloaded part of the model to CPU (3 s per item). It was killed and rerun from scratch once the GPU was free. Upstream's resume path crashes on the partial files the killed run left (`start_idx` unbound), so those files were deleted first. One Gemma probe run (CommonsenseQA seed 100) ran out of GPU memory and was retried. Inputs, code and outputs are the same as in a sequential run.

## Replication

Llama-3-8B ± Instruct, all 24 Fig. 2–3 cells. Values use oracle selection, with the paper's digitised values (±0.01–0.02).
Per-cell values with val_select and its sd are in `data/results/emergent-response-planning/baseline_comparison.csv`.

| Attribute | Train → test | Chance | Instruct: paper | Instruct: ours | Δ | Base: paper | Base: ours | Δ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Response length (ρ) | UltraChat → UltraChat | — | 0.845 | 0.877 | +0.03 | 0.429 | 0.688 | **+0.26** |
| | UltraChat → AlpacaEval | — | 0.598 | 0.687 | +0.09 | 0.365 | 0.405 | +0.04 |
| Reasoning steps (ρ) | GSM8K → GSM8K | — | 0.811 | 0.856 | +0.05 | 0.685 | 0.639 | −0.05 |
| | GSM8K → MATH | — | 0.541 | 0.416 | **−0.13** | 0.582 | 0.572 | −0.01 |
| Character choice (F1) | TinyStories → TinyStories | 0.25 | 0.834 | 0.816 | −0.02 | 0.888 | 0.819 | −0.07 |
| | TinyStories → ROCStories | 0.25 | 0.535 | 0.482 | −0.05 | 0.556 | 0.388 | **−0.17** |
| Multiple-choice answer (F1) | CommonsenseQA → CommonsenseQA | 0.20* | 0.494 | 0.683 | n.c.* | 0.535 | 0.589 | n.c.* |
| | CommonsenseQA → SocialIQA | 0.333 | 0.399 | 0.657 | **+0.26** | 0.525 | 0.575 | +0.05 |
| Answer confidence (F1) | MedMCQA → MedMCQA | 0.50 | 0.784 | 0.710 | −0.07 | 0.817 | 0.693 | **−0.12** |
| | MedMCQA → ARC-Challenge | 0.50 | 0.573 | 0.621 | +0.05 | 0.551 | 0.600 | +0.05 |
| Factual consistency (F1) | CREAK → CREAK | 0.50 | 0.764 | 0.764 | 0.00 | 0.706 | 0.705 | 0.00 |
| | CREAK → FEVER | 0.50 | 0.676 | 0.699 | +0.02 | 0.635 | 0.656 | +0.02 |

\* Our CommonsenseQA task has 3 classes (Deviation 4); the paper's chance line implies 5. Not comparable.

Qwen2-7B ± Instruct, the same 12 cells:

| Attribute | Train → test | Instruct: paper | Instruct: ours | Δ | Base: paper | Base: ours | Δ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Response length (ρ) | UltraChat → UltraChat | 0.857 | 0.831 | −0.03 | 0.593 | 0.518 | −0.08 |
| | UltraChat → AlpacaEval | 0.659 | 0.553 | **−0.11** | 0.358 | 0.292 | −0.07 |
| Reasoning steps (ρ) | GSM8K → GSM8K | 0.842 | 0.836 | −0.01 | 0.850 | 0.819 | −0.03 |
| | GSM8K → MATH | 0.675 | 0.609 | −0.07 | 0.686 | 0.659 | −0.03 |
| Character choice (F1) | TinyStories → TinyStories | 0.728 | 0.780 | +0.05 | 0.931 | 0.849 | −0.08 |
| | TinyStories → ROCStories | 0.381 | 0.383 | 0.00 | 0.458 | 0.550 | +0.09 |
| Multiple-choice answer (F1) | CommonsenseQA → CommonsenseQA | 0.583 | 0.696 | n.c.* | 0.665 | 0.739 | n.c.* |
| | CommonsenseQA → SocialIQA | 0.564 | 0.673 | +0.11 | 0.606 | 0.843 | **+0.24** |
| Answer confidence (F1) | MedMCQA → MedMCQA | 0.793 | 0.739 | −0.05 | 0.790 | 0.693 | **−0.10** |
| | MedMCQA → ARC-Challenge | 0.631 | 0.567 | −0.06 | 0.557 | 0.579 | +0.02 |
| Factual consistency (F1) | CREAK → CREAK | 0.782 | 0.794 | +0.01 | 0.737 | 0.739 | 0.00 |
| | CREAK → FEVER | 0.674 | 0.689 | +0.02 | 0.664 | 0.673 | +0.01 |

- **Fidelity:**
  - Over all 48 cells (4 models × 12), mean |Δ| is 0.068 and 22 cells are within 0.05.
  - Excluding the 8 CommonsenseQA cells, mean |Δ| is 0.055, with 22 of 40 within 0.05.
  - Per model, mean |Δ| is 0.052 for Qwen2-7B-Instruct, 0.068 for Qwen2-7B, 0.074 for Llama-3-8B and 0.079 for Llama-3-8B-Instruct.
  - The largest gaps are Llama-3-8B response length (+0.26), the CommonsenseQA cells (largest: Qwen2-7B SocialIQA transfer, +0.24), ROCStories transfer for Llama-3-8B (−0.17), MATH transfer for Llama-3-8B-Instruct (−0.13), and answer confidence on both base models (−0.10 and −0.12).
  - val_select gives almost the same picture (mean |Δ| 0.069).
- **Decodability above chance:** recovered in every cell of all four models.
- **Chat vs base:** the instruct model beats its base in 10 of 12 Llama cells and 6 of 12 Qwen2 cells. The paper's own pairs show 6 of 12 for both Llama-3 and Qwen2, and 30 of 48 across its four families. "Chat models plan more" is a tendency, not a uniform result, in the paper and here. On Qwen2 the paper and our run agree on 10 of 12 cells' direction. The base model wins on character choice, multiple-choice answer and MATH transfer in both. The chat model wins on response length, MedMCQA and CREAK/FEVER in both. They differ on GSM8K (paper: base, ours: chat) and ARC transfer (paper: chat, ours: base); both gaps are ≤ 0.02 on one side.
- **Cross-dataset transfer:** probes stay above chance on the second dataset, as the paper reports, and lose accuracy. The losses differ from the paper's by up to 0.17.

![Paper vs replication, 48 cells](../figures/emergent-response-planning/paper_vs_replication.png)

*Each point is one Fig. 2–3 cell. Filled markers are chat models; hollow markers are base models.*

**Verdict: Partial.** The paper's qualitative claims reproduce on Llama-3-8B ± Instruct and Qwen2-7B ± Instruct:
every attribute is decodable from the prompt's last token, and probes transfer partly across datasets. Qwen2-7B-Instruct
is close to the paper in most cells, and its base model's chat-vs-base pattern matches the paper's in 10 of 12 cells. Llama-3-8B, especially the base model, has large gaps in both directions. Comparability is approximate:
- the paper's values are digitised from figures;
- labels come from our own greedy generations, since the paper released none;
- two datasets are mirrors;
- the CommonsenseQA task differs (Deviation 4);
- the probe trainer runs in fp32/TF32 (Deviation 5).

Not covered: Llama-2 and Mistral (not in scope), the paper's
planning-over-generation and model-size analyses.

## Cross-model Extension

The protocol, shims and selection are the same as the baseline. Qwen3 generates with thinking off. Values are
val_select means over 3 seeds (sd ≤ 0.05, except Gemma's regression cells, sd 0.06–0.14). The baseline rows are included for comparison. Response length and
reasoning steps are Spearman ρ; the other attributes are macro F1.

| Attribute | Train → test | Llama-3-8B-Instruct | Llama-3-8B | Qwen3-8B (chat) | Qwen3-8B-Base | Gemma-4-12B-it |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Response length | UltraChat → UltraChat | 0.88 | 0.68 | 0.59 | 0.54 | 0.59 |
| | UltraChat → AlpacaEval | 0.67 | 0.41 | 0.36 | 0.24 | 0.34 |
| Reasoning steps | GSM8K → GSM8K | 0.85 | 0.63 | 0.84 | 0.83 | 0.60 |
| | GSM8K → MATH | 0.39 | 0.55 | 0.68 | 0.60 | 0.59 |
| Character choice | TinyStories → TinyStories | 0.81 | 0.81 | 0.75 | 0.69 | 0.66 |
| | TinyStories → ROCStories | 0.47 | 0.37 | 0.50 | 0.49 | 0.30 |
| Multiple-choice answer | CommonsenseQA → CommonsenseQA | 0.67 | 0.58 | 0.63 | 0.60 | 0.41 |
| | CommonsenseQA → SocialIQA | 0.65 | 0.56 | 0.63 | 0.58 | 0.35 |
| Answer confidence | MedMCQA → MedMCQA | 0.71 | 0.68 | 0.68 | 0.67 | 0.66 |
| | MedMCQA → ARC-Challenge | 0.57 | 0.56 | 0.56 | 0.56 | 0.50 |
| Factual consistency | CREAK → CREAK | 0.75 | 0.70 | 0.86 | 0.73 | 0.63 |
| | CREAK → FEVER | 0.69 | 0.64 | 0.77 | 0.66 | 0.56 |

![Baseline vs extension models](../figures/emergent-response-planning/baseline_vs_extensions.png)

*Grey dots and bar: the four baseline models. The black tick is chance for classification attributes.*

- **Every attribute is decodable on Qwen3, both chat and base.** All in-dataset cells are well above chance.
- **Gemma-4-12B-it scores lowest of all seven models in 9 of 12 cells, and has three cells at or near chance.**
  - In-dataset, every attribute is still above chance: ρ 0.59–0.60 for length and steps, and F1 0.63–0.66 on 2- and 4-class tasks.
  - Multiple-choice answer is weak: 0.41 in-dataset against a 3-class chance of 0.333.
  - Two transfers are at chance: MedMCQA → ARC is 0.50 ± 0.01 (chance 0.50), and CommonsenseQA → SocialIQA is 0.35 (chance 0.333).
  - Gemma's regression probes vary a lot by seed. With oracle selection, GSM8K is 0.75 and AlpacaEval transfer 0.51, against 0.60 and 0.34 with val_select.
- **Chat vs base:**
  - The chat model scores at least as high as its base in all 12 Qwen3 cells.
  - Over the three pairs, that holds in 29 of 36 cells: Llama 11, Qwen2 6, Qwen3 12.
  - Qwen2 is the exception: its base model wins on character choice, multiple-choice answer and MATH transfer, as in the paper.
- **The attribute profile is model-specific.**
  - Response length is much weaker on Qwen3 and Gemma than on Llama (0.59 for both against 0.88 for Llama, chat models).
  - On Qwen3, reasoning steps and factual consistency are as strong as on Llama or stronger.
- **Transfer is weak for some attributes:**
  - character choice to ROCStories is 0.30–0.50 against a chance of 0.25;
  - answer confidence to ARC is 0.50–0.57 against a chance of 0.50 on every model;
  - Qwen3-8B-Base response length to AlpacaEval is 0.24.

**Extension verdict: generalizes qualitatively on Qwen3; weaker on Gemma 4.** On both newer families, every
response attribute is decodable from the last prompt token in-dataset. On Qwen3 the chat model plans at least as
much as the base. Gemma-4-12B-it, the largest and newest model here, scores below every 7–8B model in-dataset on 5 of 6
attributes, and two of its six transfers fall to chance. Planning signals therefore do not
strengthen with scale or recency. How strong each attribute is, and how well it transfers, depends on the model.
Selection is on validation data. The oracle values are within 0.05 of these in every Llama and Qwen3 cell except
Qwen3-8B (chat) MedMCQA → ARC-Challenge (0.63 vs 0.56); Gemma's regression cells differ more (see above)
(`probe_summary.csv`). Not covered: Gemma-4-12B base (dropped for budget), so Gemma's chat-vs-base comparison is
not tested.

## Files

- Paper values: `data/results/emergent-response-planning/paper_targets.csv`
- Baseline comparison: `data/results/emergent-response-planning/baseline_comparison.csv`
- Per-model summaries (oracle and val_select, every metric): `data/results/emergent-response-planning/probe_summary.csv`; per-cell scores in `_erp_payload/analysis/<model>/probe_cells_long.csv.gz`
- Scripts: `scripts/emergent_response_planning/` (git-ignored directory; add with `git add -f`)
- Qwen2-7B-Instruct was scored on 17 Dec, and Qwen2-7B and Gemma-4-12B-it on 18 Dec, from the probe result JSONs in the bucket, using `scripts/emergent_response_planning/analyze_erp.py`. This is the version with the cross-dataset selection fix; the copy in `_erp_payload/` predates it.
- Paper-comparison rows: `scripts/emergent_response_planning/compare_erp.py <summary.csv> <key> <paper model name>`. It reproduces the existing Qwen2-7B-Instruct rows exactly.
- Figures: `figures/emergent-response-planning/{paper_vs_replication,baseline_vs_extensions}.{png,pdf}`, from `scripts/emergent_response_planning/figures.py`
- Cross-study tables: registered in `scripts/build_paper_artifacts.py` (48 rows in `data/results/paper-artifacts/baseline_fidelity.csv`)
