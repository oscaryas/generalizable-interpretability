# LLaMAs Have Feelings Too

## Sources

| Field | Value |
| :--- | :--- |
| Paper | [arXiv 2505.16491](https://arxiv.org/abs/2505.16491) · ACL 2025 Main (Di Palma et al.) |
| Code | [sisinflab/LLM-SentimentProber](https://github.com/sisinflab/LLM-SentimentProber) |
| Commit | `705f7148d16b314bdd06595250cff3c9ba9bfcff` (HEAD of `main`, 22 May 2025; no tags), used for every run |
| License | Apache-2.0 |
| Data / weights | Datasets shipped in the repo under `src/datasets/` (SHA-256 below). Weights: `meta-llama/Llama-3.2-1B-Instruct@9213176726f574b556790deb65791e0c5aa438b6`, `meta-llama/Llama-3.2-3B-Instruct@0cb88a4f764b7a12671c53f0838cd831a0843b95`, `meta-llama/Llama-3.1-8B-Instruct@0e9e39f249a16976918f6564b8830bc894c89659` |
| Activation cache | Public code, bf16 rerun (29–30 Nov 2026): `hf://buckets/JinesisAutoInterp/generalizable-interpretability/llamas-feelings/baseline/<model-key>/public/`. `cache/<dataset>__<split>__<pooling>/layer_XX.npy` + per-layer JSON sidecar (last-token and mean, every layer, all three models), `probes/<dataset>/layer_XX__<pooling>__<probe>.pth` + JSON (every fitted cell), `run/` (result CSVs, job lists, upstream checks, logs). The T4 run's caches were never uploaded and are lost (see Activation Cache) |
| Wrapper code | `scripts/llamas_feelings/` is ignored by `.gitignore:28` and will be force-added at commit. No wrapper commit exists yet, so the cache sidecars' `wrapper_git_commit` field is empty |
| Run entry points | Upstream `src/main.py` (smoke test, unchanged); upstream `probe.SentimentProbingToolkit.get_hidden_states` and `model_trainer.ModelTrainer.train_and_evaluate` called unchanged from `scripts/llamas_feelings/extract_features.py` and `scripts/llamas_feelings/fit_probes.py` |

Registry: `data/upstream_repos.csv`.

The paper probes the residual stream of three instruction-tuned Llama models for sentiment. It pools each layer's hidden states six ways (last token, mean, max, min, concatenated mean/max/min, and a parameter-free "attention" softmax pooling) and fits twelve classifiers on top, from logistic regression to XGBoost and a BiLSTM, each tuned with five Optuna trials. Its primary claims are that binary sentiment and six-way emotion are linearly decodable, with peaks in early-to-middle layers, and that last-token pooling is not the best choice (Table 3; Figure 1). The best layer for each dataset motivates SentriLlama (Table 4), which truncates the model at that layer. SentriLlama is out of scope here.

## Evaluation Protocol

| Item | Specification |
| :--- | :--- |
| Venue | ACL 2025 Main |
| Models | Llama-3.2-1B-Instruct (16 layers), Llama-3.2-3B-Instruct (28), Llama-3.1-8B-Instruct (32) |
| Data | SST-2 6,920/1,821; IMDB "reduced" 7,000/7,000 in the paper, 6,250/6,250 in the released CSVs; Rotten Tomatoes 8,530/1,066; Emotion "reduced" 6,000/2,000 (six classes) |
| Input | Raw review text, no chat template. Tokenised with `padding='max_length', max_length=128, truncation=True`; pad token = `<|eot_id|>`, right padding |
| Features | `output_hidden_states[i]` for `i in range(num_hidden_layers)`, so layer 0 is the token embedding and the last block's output is never probed. Pooled over all 128 positions, padding included |
| Probes | 12 classifiers (scikit-learn, XGBoost, LightGBM, PyTorch BiLSTM/CNN). Optuna TPE with seed 42 and 5 trials, scored on a 20% split of the train set; refit on the full train set |
| Metric | Test accuracy; macro-F1 and MCC are also logged |
| Selection | Table 3 lists, per model × dataset, the two best (layer, probe, pooling) cells and the best last-token cell, **ranked by test accuracy** |
| Seed | 42 in `reproduce_experiments.yaml`; `utils.set_seed(42)` runs in the parent process only, and probes run in spawned workers that never re-seed torch (see Release Audit) |
| Primary targets | Table 3 (36 cells) and Figure 1 (SST-2, last-token accuracy per layer per probe) |

## Release Audit

The repository is a single commit snapshot (`705f714`, four commits, no tags, no issues). It releases the full probing pipeline as scripts: `main.py`, `probe.py`, `model_trainer.py`, `utils.py` and `reproduce_experiments.yaml`, which is the exact configuration for Table 3 and Figure 1. It also ships every train/test CSV and the dataset-reduction script with PDF statistics reports. It does **not** release activations, fitted probes, per-cell result CSVs or prediction files, so every number has to be recomputed from the models.

### Repository health check

| Check | Status | Evidence |
| :--- | :--- | :--- |
| Reachable and pinned | Pass | Public, not archived; `705f7148d16b314bdd06595250cff3c9ba9bfcff` resolves; no tags |
| License | Pass | Apache-2.0 (LICENSE file; GitHub `spdx_id`) |
| Paper-to-code map | Pass | `main.py --config-file reproduce_experiments.yaml` produces every (layer, pooling, probe) cell that Table 3 and Figure 1 are drawn from. There is no script for the final top-3 ranking or for the plots |
| Dependencies | Partial | `requirements.txt` lists 17 packages with **no versions**. A fresh resolve (scikit-learn 1.9) breaks `LogisticRegression(multi_class=...)`. We pinned to versions from the release date: torch 2.6.0, transformers 4.51.3, scikit-learn 1.6.1, numpy 2.2.5, optuna 4.3.0, xgboost 3.0.0, lightgbm 4.6.0 (`requirements-pinned` in the run bundle). macOS also needs `libomp` for XGBoost |
| Model revisions | Fail | Hub ids only, no revisions; `snapshot_download` also pulls the `original/` checkpoints. We pinned the revisions listed in Sources |
| Data | Pass | All CSVs are in the repo (SHA-256 below). Reduced IMDB has 6,250/6,250 rows against 7,000/7,000 in paper Table 2. Its 100-word length cap keeps the shortest reviews (mean 93 words vs 234 in full IMDB), and 41 texts appear in both train and test. Reduced Emotion test equals the full Emotion test |
| Released artifacts | Fail | No activations, probes, result tables or predictions for any target |
| Seeds and determinism | Partial | `set_seed(42)` and deterministic cuDNN run in the parent process only. Probes run in `spawn` worker processes, which never re-seed torch, so CNN and BiLSTM results are not reproducible run to run. Each spawned worker also re-runs `logging.basicConfig(mode='w')`, truncating `experiment.log` |
| Code vs. paper | Partial | (1) "Last-token" is position 127 of a right-padded sequence, i.e. an `<|eot_id|>` pad token for every SST-2, Rotten Tomatoes and Emotion input (none exceeds 76 tokens) and for about 48% of IMDB inputs (52% are truncated). (2) Mean, max, min and attention pooling include the pad positions. (3) "Layer i" is `hidden_states[i]`: layer 0 is the embedding table and the final block is never probed. (4) dtype depends on the GPU: bf16 on compute capability 8.x, fp16 on 7.x. (5) Table 3 ranks cells by test accuracy (validation accuracy is computed but discarded). (6) Paper Table 2 says IMDB 7,000/7,000; the CSVs have 6,250/6,250. (7) Figure 1c marks layer 20 linear SVM as the best 8B last-token cell (≈0.95), while Table 3 lists layer 14 linear SVM at 0.9533 |
| Known problems | Pass | No GitHub issues, open or closed |
| Smoke test | Pass | `python main.py` unchanged, with upstream's own `test_on_reduced_dataset: true` (100 train/100 test) on Llama-3.2-1B-Instruct, SST-2, CPU, from the pinned environment. To keep it at 15 minutes, upstream's checkpoint file restricted the run to layer 15. All 72 (pooling × probe) cells completed and the final evaluation ran |

The repository is **healthy enough to start**: it is reachable and pinned, the targets map to code, the data ships with it, and the smoke test passed. The dependency, determinism and code-vs-paper items are carried into the comparability column.

Dataset SHA-256 (`src/datasets/`): `sst2_train` `34a33e60…`, `sst2_test` `ba2eda84…`, `rotten_tomatoes_train` `ec82abd5…`, `rotten_tomatoes_test` `2d0e95ef…`, `reduced_imdb_train` `b3bce7b7…`, `reduced_imdb_test` `c6cd6b1f…`, `reduced_emotion_train` `056e7887…`, `reduced_emotion_test` `2f8169dc…` (full hashes in `data/results/llamas-feelings/run_manifest.json`).

### Changes needed to execute

No upstream source file was edited. Three things were done outside the code:

1. **Pinned dependencies** (above).
2. **Pre-downloaded weights.** Models were placed at upstream's expected `models/<id>` path at pinned revisions, excluding `original/`. Upstream skips its own download when that folder exists. The HF token was passed as an environment variable; upstream's `hf_token.txt` stays empty.
3. **Two wrappers, both calling upstream functions unchanged.** Upstream `main.py` reruns the full forward pass for every (layer, pooling) pair, 6 × L passes per dataset. That is about 190 passes of 14k texts for 8B, which is not affordable.
   - `scripts/llamas_feelings/extract_features.py` runs one forward pass per batch. It then calls upstream `get_hidden_states` for each (layer, pooling) pair with the model and tokenizer replaced by memos that return the cached outputs. Tokenisation, dtype choice, autocast, layer indexing and pooling arithmetic are therefore upstream's. Against unchanged upstream extraction, the cache is bit-identical on CPU (fp32, all six poolings, layers 0, 3 and 9). On the T4 (fp16) it is bit-identical at layer 0, and at layer 5 within 1–2 fp16 ulps (max |Δ| 0.005), the expected effect of batch shape (128 vs 32) on fp16 GEMMs.
   - For 8B the per-call overhead was itself the bottleneck on the T4's 2 vCPUs, so the extractor ran with `--fast`. The forward pass still goes through upstream `get_hidden_states` (tokenisation, autocast); upstream's five pooling expressions are then applied per layer to the same tensors. In every batch, one (layer, pooling) pair is asserted bit-equal to the unchanged upstream call; no assertion failed. A CPU test of this path was bit-identical to unchanged upstream for all six poolings. The end-of-run upstream recomputation (SST-2 test, layers 0 and 4) is recorded in `verify_extract_sst2_test.json` in the 8B cache.
   - `scripts/llamas_feelings/fit_probes.py` feeds cached features to upstream `ModelTrainer.train_and_evaluate` unchanged. It records the Optuna `best_value` (validation accuracy), which upstream computes but drops. It also calls `set_seed(42)` per job, so that CNN and BiLSTM are reproducible, and runs jobs in a fork-based pool. Upstream instead uses spawned `ProcessPoolExecutor` workers that are never re-seeded.

Upstream's dtype rule picks fp16 on a T4. The paper's GPU is not stated, and an Ampere-class GPU would have given bf16. L4 (bf16) provisioning timed out three times, so all extraction ran on T4 in fp16. On the 12 GB-RAM T4 VM, upstream's `device_map='auto'` offloads part of 8B to disk.

## Activation Cache

**bf16 rerun (current).** All caches come from the public code path. They are in `hf://buckets/JinesisAutoInterp/generalizable-interpretability/llamas-feelings/baseline/<model-key>/public/` (4,696 files, sizes checked against the machine after upload): one `layer_XX.npy` per layer for last-token and mean pooling, every layer, train and test, all four datasets and all three models, with a per-layer JSON sidecar (model id and revision, dataset/split/count, pooling, layer, dtype, attention implementation, upstream commit, seed, SHA-256) and an `index.npz` with the labels. Arrays are the bf16 bit pattern stored as `uint16`; each sidecar gives the one-line decode. Max, min and attention features (about 60 GB more) were used for fitting on the machine and not uploaded. Every fitted probe is saved under `probes/` as a `.pth`: logistic regression and linear SVM as `nn.Linear` state dicts, BiLSTM and CNN as upstream's state dicts, other sklearn/boosting probes as the fitted object inside the `.pth`, each with a JSON sidecar holding its metrics and hyper-parameters.

**T4 run (superseded, lost).** Its caches were never uploaded (HF bucket 403 at the time) and the local staging copy was lost on 29 Nov 2026 when the temporary directory was cleared. They totalled about 97 GB at full size; staging had kept last-token and mean pooling only:
- 1B and 3B: every layer.
- 8B: last-token at 20 layers {0–4, 6, 8–12, 14, 16, 18, 20, 22, 24, 26, 28, 30}; mean at 12 layers {0–4, 8, 9, 11, 12, 14, 16, 24}.

Their max, min and attention arrays were deleted after fitting, and every cache file's hash and shape is listed in `data/results/llamas-feelings/run_manifest.json`. For 8B only the layers some fitted cell needed were extracted: a first full-layer 8B run was lost when the session ended mid-download (see Deviations).

## Replication

All numbers are single runs at seed 42 (the paper's only seed). They come from upstream `ModelTrainer`: 5 Optuna trials on an 80/20 split of the train set, refit on the full train set, test accuracy. Every fitted cell, with its validation accuracy and chosen hyper-parameters, is in `data/results/llamas-feelings/probe_cells.csv`. Upstream's per-cell prediction TSVs and probe weights are kept in the run's scratch work directory.

### Table 3: the 36 published cells, refitted at the same layer, probe and pooling

| Model | Dataset | # | Layer | Probe | Pooling | Paper | Replication | Δ | Val. acc. |
| :--- | :--- | ---: | ---: | :--- | :--- | ---: | ---: | ---: | ---: |
| 1B | SST-2 | 1 | 10 | SVM (kernel) | attn | 0.9450 | 0.9303 | -0.0147 | 0.9155 |
| 1B | SST-2 | 2 | 10 | SVM (kernel) | mean | 0.9450 | 0.9303 | -0.0147 | 0.9155 |
| 1B | SST-2 | 3 | 8 | SVM (kernel) | last-token | 0.9352 | 0.9160 | -0.0192 | 0.9082 |
| 1B | IMDB | 1 | 8 | LR | mean | 0.9400 | 0.9402 | +0.0002 | 0.9472 |
| 1B | IMDB | 2 | 8 | LR | attn | 0.9396 | 0.9400 | +0.0004 | 0.9496 |
| 1B | IMDB | 3 | 8 | Lin. SVM | last-token | 0.9009 | 0.9016 | +0.0007 | 0.8824 |
| 1B | Rotten T. | 1 | 8 | Lin. SVM | concat | 0.8939 | 0.8931 | -0.0008 | 0.9039 |
| 1B | Rotten T. | 2 | 8 | LR | concat | 0.8939 | 0.8940 | +0.0001 | 0.8980 |
| 1B | Rotten T. | 3 | 8 | SVM (kernel) | last-token | 0.8789 | 0.8771 | -0.0018 | 0.8869 |
| 1B | Emotion | 1 | 1 | Lin. SVM | concat | 0.7880 | 0.5905 | -0.1975 | 0.7767 |
| 1B | Emotion | 2 | 10 | LightGBM | max | 0.7880 | 0.6295 | -0.1585 | 0.6208 |
| 1B | Emotion | 3 | 7 | Lin. SVM | last-token | 0.6830 | 0.6765 | -0.0065 | 0.6733 |
| 3B | SST-2 | 1 | 5 | SVM (kernel) | concat | 0.9594 | 0.8869 | -0.0725 | 0.8974 |
| 3B | SST-2 | 2 | 12 | SVM (kernel) | concat | 0.9577 | 0.9583 | +0.0006 | 0.9501 |
| 3B | SST-2 | 3 | 13 | Lin. SVM | last-token | 0.9522 | 0.9522 | +0.0000 | 0.9436 |
| 3B | IMDB | 1 | 4 | LR | attn | 0.9523 | 0.8994 | -0.0529 | 0.9064 |
| 3B | IMDB | 2 | 14 | LR | mean | 0.9522 | 0.9462 | -0.0060 | 0.9480 |
| 3B | IMDB | 3 | 13 | SVM (kernel) | last-token | 0.9177 | 0.9184 | +0.0007 | 0.9144 |
| 3B | Rotten T. | 1 | 3 | LR | concat | 0.9090 | 0.8124 | -0.0966 | 0.8030 |
| 3B | Rotten T. | 2 | 3 | CNN | mean | 0.9071 | 0.7598 | -0.1473 | 0.7556 |
| 3B | Rotten T. | 3 | 13 | Lin. SVM | last-token | 0.8949 | 0.8949 | +0.0000 | 0.9168 |
| 3B | Emotion | 1 | 1 | MLP | concat | 0.8220 | 0.8110 | -0.0110 | 0.8117 |
| 3B | Emotion | 2 | 0 | LightGBM | concat | 0.8195 | 0.8165 | -0.0030 | 0.7925 |
| 3B | Emotion | 3 | 4 | Lin. SVM | last-token | 0.6940 | 0.6925 | -0.0015 | 0.7025 |
| 8B | SST-2 | 1 | 3 | LR | concat | 0.9605 | 0.8490 | -0.1115 | 0.8584 |
| 8B | SST-2 | 2 | 14 | LR | concat | 0.9599 | 0.9594 | -0.0005 | 0.9429 |
| 8B | SST-2 | 3 | 14 | Lin. SVM | last-token | 0.9533 | 0.9533 | +0.0000 | 0.9451 |
| 8B | IMDB | 1 | 4 | SVM (kernel) | concat | 0.9579 | 0.8811 | -0.0768 | 0.8840 |
| 8B | IMDB | 2 | 16 | SVM (kernel) | mean | 0.9576 | 0.9534 | -0.0042 | 0.9440 |
| 8B | IMDB | 3 | 11 | Lin. SVM | last-token | 0.9273 | 0.9267 | -0.0006 | 0.9160 |
| 8B | Rotten T. | 1 | 9 | MLP | mean | 0.9203 | 0.8687 | -0.0516 | 0.8980 |
| 8B | Rotten T. | 2 | 14 | CNN | mean | 0.9203 | 0.9081 | -0.0122 | 0.9250 |
| 8B | Rotten T. | 3 | 14 | LR | last-token | 0.9183 | 0.9174 | -0.0009 | 0.9244 |
| 8B | Emotion | 1 | 0 | Lin. SVM | concat | 0.8685 | 0.8685 | +0.0000 | 0.8642 |
| 8B | Emotion | 2 | 0 | LightGBM | max | 0.8655 | 0.8655 | +0.0000 | 0.8592 |
| 8B | Emotion | 3 | 4 | Lin. SVM | last-token | 0.6885 | 0.6880 | -0.0005 | 0.6633 |

**Summary.** 36/36 cells fitted. Mean |Δ| = 0.0296, median |Δ| = 0.0024. 16 cells are within 0.001 of the paper (5 equal when rounded to four decimals) and 22 within 0.01. The largest miss is 1B Emotion row 1 (L1 linear SVM, concat), Δ = -0.1975. Cells at layers 1–5: n = 10, mean |Δ| = 0.0768, 2 within 0.01. All other cells (layer 0 or ≥ 6): n = 26, mean |Δ| = 0.0115, 20 within 0.01.

Agreement depends on the layer:

- **Layer 0 and middle layers mostly reproduce closely.** Examples: 1B IMDB L8 LR mean 0.9402 vs 0.9400; 1B Rotten Tomatoes L8 LR concat 0.8940 vs 0.8939; 3B SST-2 L13 linear SVM last-token 0.9522 = 0.9522; 3B Rotten Tomatoes L13 0.8949 = 0.8949; 8B SST-2 L14 linear SVM 0.9533 = 0.9533; 8B Emotion L0 linear SVM concat 0.8685 = 0.8685 and L0 LightGBM max 0.8655 = 0.8655. Five cells are equal when rounded to four decimals, and 16 are within 0.001. That indicates the same data, split and probe search as the paper. It does not make the execution path identical (see Comparability).
- **On the binary tasks, the paper's winners at layers 1–5 do not reproduce for 3B and 8B.** 3B SST-2 L5 kernel SVM concat: 0.8869 vs 0.9594. 3B IMDB L4 LR attention: 0.8994 vs 0.9523. 3B Rotten Tomatoes L3 LR concat: 0.8124 vs 0.9090 (CNN 0.7598 vs 0.9071). 8B SST-2 L3 LR concat: 0.8490 vs 0.9605. For four of these cells, the same probe and pooling reaches (or nearly reaches) the paper's value at a middle layer in `probe_cells.csv`:
  - 3B SST-2 kernel SVM concat: L12 0.9583 (paper L5 0.9594);
  - 3B IMDB LR attention: L12 0.9486 (paper L4 0.9523);
  - 3B Rotten Tomatoes LR concat: L16 0.9071 (paper L3 0.9090);
  - 8B SST-2 LR concat: L14 0.9594 (paper L3 0.9605).

  The 3B Rotten Tomatoes CNN mean cell and the 8B IMDB kernel-SVM concat cell (0.8811 vs 0.9579 at L4) were fitted only at the paper's layer, so whether their values reappear at middle layers is **untested**. In our runs, accuracy on the binary tasks rises steadily with depth up to layers 8–16 for every pooling (`probe_cells.csv`; Figure 1 curves). The paper's own Figure 1 shows the same rise for last-token. The early-layer rows of Table 3 may be mislabelled or come from a run we cannot reconstruct. But our execution path differs from upstream's (batch size, worker seeding, fp16; see Comparability), so these misses cannot yet be attributed to the paper. That would need a rerun of these cells with upstream's batch size 32 and its own execution and seeding behaviour.
- **Remaining misses.**
  - 1B SST-2 kernel-SVM cells are 1.5–1.9 pp low.
  - 1B Emotion L1 linear SVM concat scores 0.5905 vs 0.7880. Its validation accuracy is 0.7767, so the refit on the full train set went wrong: `LinearSVC(max_iter=1000)` does not converge on unscaled 6,144-dimensional concat features, and the refit lands elsewhere. LR on the same cell gives 0.7750.
  - 1B Emotion L10 LightGBM max scores 0.6295 vs 0.7880.
  - 3B Emotion L1 MLP concat is 1.1 pp low.
  - 8B Rotten Tomatoes L9 MLP mean is 5.2 pp low, and the L14 CNN 1.2 pp low. CNN, BiLSTM and LightGBM are the most version-sensitive probes; upstream also leaves CNN and BiLSTM unseeded in its worker processes.
- **The paper's best-layer narrative is only partly supported.** On SST-2, IMDB and Rotten Tomatoes, the best cells in our runs sit at layers 8–16 for all three models, not at layers 3–5. On Emotion, the best cells really are at layers 0–1 with concat, max or min pooling, as the paper reports.

### Figure 1: SST-2 last-token accuracy per layer

![Figure 1 replication](../figures/llamas-feelings/figure1_last_token_sst2.png)

The curves reproduce the paper's Figure 1. Layer 0 last-token is at chance for every model: it is the embedding of the constant pad token. Accuracy rises through the early layers, linear probes plateau around layers 8–20, and the tree, KNN and naive-Bayes probes trail by 10–20 pp. Best last-token cells: 1B L10 logistic-regression 0.9303 (paper: L8 kernel SVM ≈0.94; our kernel SVM at L8 gives 0.9160, Table 3 lists 0.9352). 3B L13 linear-svm 0.9522 (paper: L13 linear SVM ≈0.95, the same cell). 8B L14 logistic-regression 0.9539. The paper's Figure 1c marks L20 linear SVM ≈0.95; ours gives 0.9528 there, and 0.9533 at L14, where Table 3 lists 0.9533. The six cheaper probes were run on every 1B layer and on even 3B/8B layers. The kernel SVM, random forest, XGBoost, LightGBM and MLP appear only at 1B layer 8 (budget).

### Selection on test data versus validation data, and a bag-of-words control

Table 3 ranks cells by **test** accuracy, so its top-1 numbers are oracle maxima over 12 probes × 6 poolings × all layers (exploratory). The table below compares four selection regimes inside one fixed search space. The space is logistic regression over the layer and pooling grid in the protocol (1B: all 16 layers × 6 poolings; 3B: 8 layers × 6 poolings; 8B: 8 layers × 5 poolings, concat omitted for CPU budget):

- the paper's top-1, test-selected over the full space;
- our grid, selected on test accuracy;
- our grid, selected on the 20% validation split of the train set that upstream already computes;
- the best last-token cell, validation-selected.

The bag-of-words control is a TF-IDF (uni+bigram) or binary unigram logistic regression on the same CSVs, with the same Optuna protocol (`scripts/llamas_feelings/bow_control.py`, `bow_control.csv`).

| Model | Dataset | Paper top-1 (test-selected, 12 probes) | Ours, LR grid, test-selected | Ours, LR grid, validation-selected | Best last-token (val.-sel.) | TF-IDF LR | Unigram LR |
| :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: |
| 1B | SST-2 | 0.9450 (L10 non-linear-svm attention) | 0.9429 (L10 logistic-regression mean) | 0.9429 (L10 logistic-regression mean) | 0.9281 (L8 logistic-regression) | 0.8105 | 0.8116 |
| 1B | IMDB | 0.9400 (L8 logistic-regression mean) | 0.9402 (L8 logistic-regression mean) | 0.9400 (L8 logistic-regression attention) | 0.9000 (L8 logistic-regression) | 0.8878 | 0.8642 |
| 1B | Rotten T. | 0.8939 (L8 linear-svm concat-mean-max-min) | 0.8940 (L8 logistic-regression concat-mean-max-min) | 0.8856 (L8 logistic-regression attention) | 0.8743 (L8 logistic-regression) | 0.7880 | 0.7730 |
| 1B | Emotion | 0.7880 (L1 linear-svm concat-mean-max-min) | 0.7750 (L1 logistic-regression concat-mean-max-min) | 0.7750 (L1 logistic-regression concat-mean-max-min) | 0.6620 (L7 logistic-regression) | 0.8235 | 0.8545 |
| 3B | SST-2 | 0.9594 (L5 non-linear-svm concat-mean-max-min) | 0.9566 (L12 logistic-regression concat-mean-max-min) | 0.9566 (L12 logistic-regression concat-mean-max-min) | 0.9423 (L16 logistic-regression) | 0.8105 | 0.8116 |
| 3B | IMDB | 0.9523 (L4 logistic-regression attention) | 0.9490 (L12 logistic-regression mean) | 0.9390 (L24 logistic-regression attention) | 0.9112 (L12 logistic-regression) | 0.8878 | 0.8642 |
| 3B | Rotten T. | 0.9090 (L3 logistic-regression concat-mean-max-min) | 0.9071 (L16 logistic-regression concat-mean-max-min) | 0.9071 (L16 logistic-regression concat-mean-max-min) | 0.8809 (L16 logistic-regression) | 0.7880 | 0.7730 |
| 3B | Emotion | 0.8220 (L1 mlp concat-mean-max-min) | 0.8125 (L1 logistic-regression concat-mean-max-min) | 0.8125 (L1 logistic-regression concat-mean-max-min) | 0.6790 (L4 logistic-regression) | 0.8235 | 0.8545 |
| 8B | SST-2 | 0.9605 (L3 logistic-regression concat-mean-max-min) | 0.9533 (L12 logistic-regression attention) | 0.9522 (L16 logistic-regression last-token) | 0.9522 (L16 logistic-regression) | 0.8105 | 0.8116 |
| 8B | IMDB | 0.9579 (L4 non-linear-svm concat-mean-max-min) | 0.9576 (L16 logistic-regression attention) | 0.9525 (L12 logistic-regression attention) | 0.9230 (L12 logistic-regression) | 0.8878 | 0.8642 |
| 8B | Rotten T. | 0.9203 (L9 mlp mean) | 0.9146 (L16 logistic-regression mean) | 0.9146 (L16 logistic-regression mean) | 0.9118 (L16 logistic-regression) | 0.7880 | 0.7730 |
| 8B | Emotion | 0.8685 (L0 linear-svm concat-mean-max-min) | 0.8420 (L0 logistic-regression min) | 0.8385 (L0 logistic-regression max) | 0.6785 (L4 logistic-regression) | 0.8235 | 0.8545 |

Inside the fixed logistic-regression grid, choosing layer and pooling on the validation split costs little. The validation-selected test accuracy is on average 0.0024 (at most 0.0099) below the test-selected oracle. This is the only test-selection effect this control measures. The 0.0084 average gap to the paper's top-1 mixes test-set selection with a much larger search space (12 probes × 6 poolings × all layers, against our logistic-regression grid) and with rerun differences. It therefore does not identify how optimistic the paper's test selection is. The validation-selected cells sit at layers 8–24 (mostly 8–16) for the binary tasks and at layers 0–1 for Emotion. Best-of-grid pooling beats the best last-token cell by 0.048 on average (range 0.000–0.160; the largest gains are on Emotion), which supports the paper's claim that last-token is not the best pooling.

**Bag-of-words control.** On SST-2, IMDB and Rotten Tomatoes, the validation-selected probe beats the better bag-of-words LR by 0.051–0.145, so the binary-sentiment probes read more than word identity. On Emotion, a binary unigram LR on raw text (0.8545) **beats** the validation-selected probe for every model (by 0.016–0.080). It also beats the paper's own 1B and 3B Emotion top-1 (0.7880, 0.8220), and is only 0.014 below the paper's 8B top-1 (0.8685, layer 0). The Emotion results peak at the embedding layer (8B) or the first block (1B, 3B), with max/min/concat pooling. Lexical cues are therefore a strong, unresolved confound: the probes do not beat a unigram baseline. No matched lexical-ablation or incremental-information test was run.

![Paper vs replication](../figures/llamas-feelings/paper_vs_replication.png)

**Verdict: Partial.** Under a regenerated, modified execution path (see Comparability), 22 of 36 Table 3 cells are within 0.01 of the paper and 16 within 0.001. 5 are equal when rounded to four decimals. Most layer-0 and middle-layer cells agree. Not reproduced: the paper's winning binary-sentiment cells at layers 1–5 for 3B and 8B, which are 5–15 pp lower at the stated layer. Four of them are recovered at layers 12–16 (3B SST-2 kernel SVM concat, 3B IMDB LR attention, 3B Rotten Tomatoes LR concat, 8B SST-2 LR concat); 3B Rotten Tomatoes CNN mean and 8B IMDB kernel-SVM concat are untested at middle layers. Also missed: two 1B Emotion cells (16–20 pp lower), the 1B SST-2 kernel-SVM cells (1.5–1.9 pp lower) and 8B Rotten Tomatoes L9 MLP (5 pp lower). Attributing these misses to the paper rather than to our execution path needs a rerun at batch size 32 with upstream's execution and seeding. Figure 1 is recovered qualitatively, and its 3B and 8B annotated cells numerically. Supported: linear decodability of binary sentiment, and pooled (mean, attention, concat) features beating last-token. Not reproduced: the very-early best layers for binary sentiment. Unresolved: whether the Emotion probes carry more than lexical information, since they do not beat a unigram baseline. Within our fixed logistic-regression grid, test selection is only 0.0024 (at most 0.0099) above validation selection.

**Comparability: regenerated features, modified execution path (reduced).** The same released code, commit, data files, seed, Optuna search and metric were used, but the execution differs from upstream `reproduce_experiments.yaml` in these ways:

- **Extraction batch size.** 128 (1B), 96 (3B) and 16 (8B), against upstream's 32. Padding is fixed at 128 tokens, so the inputs are identical. But fp16 GEMMs differ with batch shape: against upstream's batch-32 recomputation, activations differ by up to 0.005 absolute (layer 5, 1–2 fp16 ulp); layer 0 is bit-identical.
- **Dtype and hardware.** fp16 on a T4. The paper's GPU is not stated; Ampere-class hardware would have given bf16.
- **8B memory placement.** Upstream's `device_map='auto'` disk-offloaded part of 8B on a 12 GB-RAM VM. The `--fast` pooling path was asserted bit-equal to the upstream call once per batch.
- **Probe execution.** Per-job `set_seed(42)` and a fork-based pool, against upstream's spawned, never re-seeded workers. This matters most for the CNN and BiLSTM cells and also changes the RNG state seen by every other probe.
- **Dependencies.** Versions pinned by us (upstream pins none).
- **Logging only.** Validation accuracy is recorded; this does not change any prediction.

Because of these differences, the misses could not at first be attributed to the paper rather than to our execution path. The bf16 rerun below removes the extraction differences.

### bf16 rerun at the authors' extraction settings (29–30 Nov 2026)

The rerun removes the extraction differences listed above. The retained results come from one Vast.ai A100 PCIe 40 GB (compute capability 8.0, so upstream's dtype rule picks **bf16**); an earlier attempt on an L40S was lost before anything was uploaded. Features were re-extracted for all three models at upstream's **batch size 32**, through the **unmodified upstream pooling call** for every (layer, pooling) pair, with the whole model in GPU memory (no disk offload). Package versions are the T4 run's. Against unchanged upstream extraction, the cache is **bit-identical** for all six poolings at layers 0, 3, 5 and 12 on 64 SST-2 test texts for every model (72/72 checks exact; `run/` in the bucket). Probe fitting is unchanged from the T4 run: upstream `ModelTrainer`, seed 42, per-job `set_seed(42)` in a fork pool. That seeding only affects the CNN and BiLSTM cells; logistic regression and the SVMs are seeded through `random_state`.

**Table 3 (all 36 cells).** 17 cells are within 0.001 of the paper (16 in the T4 run), 22 within 0.01 (22), and the median |Δ| is 0.0016 (0.0024). bf16 and T4 values agree within 0.005 on 30/36 cells. The six exceptions (bf16 − T4) are 1B Emotion linear SVM on concat (+0.1785), 1B Emotion LightGBM on max (−0.3030), 1B Emotion linear SVM on last-token (−0.0145), 3B IMDB mean LR (+0.0051), 8B Rotten Tomatoes mean MLP (+0.0056) and 8B Rotten Tomatoes mean CNN (+0.0113). The two large swings are **anomalous and unexplained**. For the linear SVM, the bf16 fit log shows repeated `LinearSVC` convergence warnings, and its bf16 validation and test accuracies agree (0.758 / 0.769), so the bf16 value may be the better-converged one. For LightGBM, validation accuracy barely moved (T4 0.621, bf16 0.606) while test accuracy fell to 0.327, and the chosen hyper-parameters changed. Labels (0–5), the multiclass flag and LightGBM's multiclass objective were checked and are correct. No repeated fit or confusion matrix was run, so sensitivity to the small fp16/bf16 feature differences is a hypothesis, not a finding. Per-cell values: `table3_bf16_rerun.csv`.

**The early-layer misses are not explained by the extraction differences.** Every 3B/8B cell at layers 3–5 that missed in the T4 run misses by the same amount in bf16:

| Model | Dataset | # | Layer | Probe | Pooling | Paper | T4 fp16 | bf16 | Δ (bf16) | Best layer in bf16 LR grid (same dataset) |
| :--- | :--- | ---: | ---: | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| 8B | IMDB | 1 | 4 | SVM (kernel) | concat | 0.9579 | 0.8811 | 0.8810 | -0.0769 | L16 mean: 0.9568 |
| 8B | SST-2 | 1 | 3 | LR | concat | 0.9605 | 0.8490 | 0.8462 | -0.1143 | L14 mean: 0.9561 |
| 3B | IMDB | 1 | 4 | LR | attn | 0.9523 | 0.8994 | 0.8987 | -0.0536 | L14 mean: 0.9514 |
| 3B | Rotten Tomatoes | 1 | 3 | LR | concat | 0.9090 | 0.8124 | 0.8086 | -0.1004 | L13 mean: 0.9034 |
| 3B | Rotten Tomatoes | 2 | 3 | CNN | mean | 0.9071 | 0.7598 | 0.7608 | -0.1463 | L13 mean: 0.9034 |
| 3B | SST-2 | 1 | 5 | SVM (kernel) | concat | 0.9594 | 0.8869 | 0.8847 | -0.0747 | L16 mean: 0.9517 |

Extraction batch size, fp16 vs bf16, disk offload and our memoised pooling path are therefore ruled out under our pinned environment. What remains untested: probe execution (per-job seeding in a fork pool instead of upstream's spawned, unseeded workers, which matters for the CNN cell), the paper's unknown dependency versions and its unknown GPU. The seed sweep below rules out seeding. Within those limits, these six Table 3 values cannot be reproduced from the released code at the stated layer, probe and pooling. Accuracies close to them do appear in the middle layers. The best logistic-regression cell per dataset sits at layers 13–16 (last-token and mean grid at every Table 3 layer plus 0, 1, 2, 4, 8, 12, 16, 24) and comes within 0.008 of the paper's early-layer number. But that best cell mostly uses a different probe or pooling from the published one, and the implied layer shifts are not consistent. Only for 3B Rotten Tomatoes mean pooling is the same pooling matched (paper's layer-3 value 0.9071, our layer 13 0.9034, though with LR rather than the CNN). Mislabelled layers in Table 3 are therefore **one plausible hypothesis, not an established explanation**. The concat and attention cells were not gridded across layers in this run.

**Selection.** Within the bf16 logistic-regression grid (restricted to the final job lists), picking the layer and pooling on validation accuracy instead of test accuracy costs at most 0.0055 per model and dataset (median 0.0012; `bf16_selection.csv`). This says nothing about Table 3's own test-set selection, which searches over 12 probes, six poolings and every layer (see the selection section above).

**Scope of the rerun's grids.** Figure 1 (SST-2, last-token, six probes) was refitted at every layer for all three models (`bf16_figure1.csv`). The logistic-regression grid covers every layer and all six poolings for 1B. For 3B and 8B it covers last-token and mean only, at the layers above, because a single 8B logistic-regression fit took about 35 minutes and the full grid would have taken about 26 hours. The remaining last-token/mean cells can be fitted later from the bucket caches without a GPU. The raw grid CSVs also hold 43 cells fitted before the trim (3B: 12 Emotion cells with attention, max, min or concat; 8B: 26 attention/max/min cells and 5 extra last-token/mean layers). `analyze_bf16.py` drops them so that the grid is regular.

### Seed sweep of the Table 3 cells (30 Nov 2026)

All 36 Table 3 cells were refitted with seeds 1, 2, 3 and 4, on top of seed 42 from the bf16 rerun. The features were re-extracted with the same settings on two Vast.ai A100 SXM4 machines: 80 GB for 1B and 3B, 40 GB for 8B. Against unchanged upstream extraction, every check was again exact (72/72). The features themselves carry no seed. The seed goes everywhere upstream uses one: the 80/20 train/validation split, Optuna's TPE sampler, every sklearn/boosting `random_state` and torch initialisation. Per-cell values are in `table3_seed_sweep.csv`. The fitted probes for every seed are in the bucket under `<model-key>/public/seeds/seed_<s>/probes/`, with the raw results under `seeds/run/`.

- **Seed 42 matches the paper where the other seeds don't.** The released reproduction configuration specifies seed 42, and six paper cells are matched to four decimals by our seed-42 run and by none of the four other seeds. This is consistent with the paper using that configuration, though it does not prove the paper's exact execution. For example, the 8B Emotion L0 linear SVM on concat gives 0.8685 at seed 42 against 0.788–0.869 at seeds 1–4.
- **Seed noise is large for some probes.** The median standard deviation across the five seeds is 0.006. A single seed can still move a cell by 5–8 pp, through the split or the five-trial hyper-parameter search; examples are the 8B Emotion L4 linear SVM (0.605 at seed 2 against 0.684–0.689) and the 3B SST-2 L12 kernel SVM (0.943 against 0.956–0.958).
- **Five small misses are within seed noise.** Each misses the paper by more than 0.01 at seed 42 but is within 0.01 at some other seed: the three 1B SST-2 kernel-SVM cells (best seeds 0.9456, 0.9462 and 0.9347 against 0.9450, 0.9450 and 0.9352), 1B Emotion linear SVM on concat (0.7855 against 0.788) and 3B Emotion MLP on concat (0.8235 against 0.822).
- **Overall:** the best of the five seeds is within 0.001 of the paper for 22 of 36 cells and within 0.01 for 27. The paper's value lies inside the five-seed range for 19 cells.

**Eight cells miss under every seed:**

| Model | Dataset | Layer | Probe | Pooling | Paper | Range over 5 seeds | Smallest gap |
| :--- | :--- | ---: | :--- | :--- | ---: | :--- | ---: |
| 8B | SST-2 | 3 | LR | concat | 0.9605 | 0.8402–0.8528 | 0.1077 |
| 8B | IMDB | 4 | SVM (kernel) | concat | 0.9579 | 0.8285–0.8907 | 0.0672 |
| 8B | Rotten Tomatoes | 9 | MLP | mean | 0.9203 | 0.8705–0.8912 | 0.0291 |
| 3B | Rotten Tomatoes | 3 | CNN | mean | 0.9071 | 0.6867–0.7608 | 0.1463 |
| 3B | Rotten Tomatoes | 3 | LR | concat | 0.9090 | 0.7946–0.8105 | 0.0985 |
| 3B | SST-2 | 5 | SVM (kernel) | concat | 0.9594 | 0.8715–0.8918 | 0.0676 |
| 3B | IMDB | 4 | LR | attn | 0.9523 | 0.8803–0.9059 | 0.0464 |
| 1B | Emotion | 10 | LightGBM | max | 0.7880 | 0.3265–0.6400 | 0.1480 |

These are the six early-layer misses, plus 8B Rotten Tomatoes L9 MLP and 1B Emotion LightGBM. For the five early-layer logistic-regression and SVM cells, the five-seed range is narrow compared with the gap to the paper (the best seed is still 4.6–10.8 pp short). None of the five tested seeds recovers them, and neither do the extraction path, the batch size or the dtype. The CNN cell (3B Rotten Tomatoes L3) is less settled: our wrapper seeds torch per job and fits CNN and BiLSTM on the CPU (`fit_probes.py` without `--on-gpu`), whereas upstream fits them on the GPU in spawned workers whose torch RNG is never seeded. That orchestration was not reproduced.

Also untested: the paper's unknown dependency versions, model revisions and GPU. Our T4/fp16 and A100/bf16 runs agree on these cells within 0.004, which makes a large hardware effect unlikely, but it is not ruled out. The 1B Emotion LightGBM cell is unstable across seeds (0.33–0.64), and every seed is far below the paper's 0.788. Without the authors' per-cell outputs, a different library version or a transcription error in Table 3 cannot be told apart. (The paper gives 0.788 for both 1B Emotion rows, but the linear-SVM row reaches 0.7855 at seed 3, so the shared value is not by itself evidence of a copy.)

## Failure Taxonomy

The baseline is only partly recovered, so the misses are classified below.

| Class | Status | Evidence |
| :--- | :--- | :--- |
| Implementation | Passed (extraction) | bf16 rerun: batch 32, unmodified upstream pooling call, no offload; cache bit-identical to unchanged upstream extraction (72/72 checks). The early-layer misses are unchanged from the T4 run, so the tested extraction differences do not explain them. A five-seed sweep (42, 1–4) leaves them in place, while seed 42 reproduces six paper cells exactly, at four decimals. Still different from upstream: CNN/BiLSTM are fitted on the CPU with per-job torch seeding (upstream: GPU, unseeded spawned workers). Dependency versions, model revisions and GPU may differ from the paper's |
| In-domain learning | Passed | Probes reach paper-level accuracy at layer 0 and middle layers: bf16 rerun 17/36 cells within 0.001, 6 equal at four decimals (T4 run: 16/36, 5) |
| Cross-dataset generalization | Not applicable | The paper trains and tests within each dataset |
| Released checkpoint compatibility | Insufficient | No probes or features were released |
| Specification consistency | Failed | Table 3's early-layer rows conflict with the layer curves in our runs and with the paper's own Figure 1. Figure 1c and Table 3 name different best 8B last-token layers (20 vs 14); we reproduce both values (0.9528 and 0.9533). IMDB size is 7,000/7,000 in Table 2 vs 6,250/6,250 in the CSVs |
| Artifact completeness | Failed | No per-cell result CSVs or predictions, so the exact source of the early-layer values cannot be traced |

The misses are concentrated in the paper's best binary-sentiment cells at layers 3–5 for 3B and 8B. The bf16 rerun at the authors' extraction settings reproduces each of them to within 0.004 of the T4 value, so the tested extraction differences do not explain them. Under five probe seeds, the best seed is still 4.6–14.6 pp short on each of them (`table3_seed_sweep.csv`). Untested: upstream's GPU, unseeded-worker execution of the CNN cell, and the paper's dependency versions, model revisions and hardware. Accuracies within 0.008 of them appear at layers 13–16, mostly with a different probe or pooling. The "very early layer" claim for binary sentiment is **not reproduced**. Mislabelled layers in Table 3 are one plausible hypothesis, not an established explanation.

## Deviations

- **Hardware and dtype.** T4 in fp16 (L4 unavailable after three attempts). 8B partly disk-offloaded by upstream's own `device_map='auto'` on a 12 GB-RAM VM.
- **Search budget (CPU).** Probes were fitted on a 10-core laptop, so the full 12 × 6 × L grid was not run:
  - Table 3: all 36 cells were fitted.
  - Figure 1: six cheaper probes (LR, linear SVM, Gaussian NB, KNN, decision tree, BiLSTM) on every 1B layer and on even layers for 3B/8B. The kernel SVM, random forest, XGBoost, LightGBM and MLP appear only at 1B layer 8; upstream's CNN takes more than 30 minutes per job on CPU and was dropped from Figure 1.
  - Selection grid: logistic regression only, layers and poolings as stated above.
- **Activation cache.** T4 run: not uploaded (HF bucket 403) and since lost. bf16 rerun: uploaded (last-token and mean, every layer, all models), with every fitted probe as `.pth`; max, min and attention features not uploaded.
- **bf16 rerun scope.** Logistic-regression grid for 3B/8B trimmed to last-token and mean pooling at layers {0, 1, 2, 4, 8, 12, 16, 24} plus the Table 3 layers, for compute cost (about 35 minutes per 8B fit). 1B grid: every layer and pooling. A first rerun machine was lost mid-fit (nothing uploaded at that point); the second run uploaded caches after each model's extraction and probes every 10 minutes.
- **Session losses.** The first T4 VM disappeared server-side after about 50 minutes, losing the 3B features not yet pulled (3B was re-extracted). A later 8B run was lost because our orchestration script stopped the session after a failed download of files over about 1.5 GB. 8B was re-extracted with only the needed layers, keeping every file under about 1.1 GB.
- **Wrapper changes.** Validation accuracy recorded; torch seeded per job (CNN, BiLSTM); layer-major storage; `--fast` pooling path for 8B (verified bit-equal).

## Cross-model Extension

**Diagnostic only.** The baseline is only partly recovered, so these runs test whether the paper's layer and pooling findings hold on other architectures, not whether its numbers are right. Run 1 Dec 2026.

**Models and code.** `Qwen/Qwen3-8B@b968826d` (36 layers), `google/gemma-3-4b-it@093f9f38` (34) and `google/gemma-3-12b-it@96b6f1ec` (48), extracted with the authors' code at the pinned commit. The protocol is the bf16 rerun's: Vast.ai A100s in bf16, batch 32, the unmodified upstream pooling call, raw text, `max_length=128`, tokenizer defaults and seed 42.
- **Upstream checks:** exact on every model, 24/24 each.
- **One compatibility shim:** Gemma-3 4B/12B load as `Gemma3ForConditionalGeneration` and keep `num_hidden_layers`/`hidden_size` under `text_config`. `extract_features.py` aliases both onto the top-level config so that upstream's `get_total_layers` works. Nothing else changes, and every sidecar records the shim (`compat_shim`).
- **Bucket:** `llamas-feelings/extensions/<model-key>/public/`, holding last-token and mean caches for every layer, every fitted probe as `.pth`, and `run/` with the result CSVs, job lists, upstream checks and logs. 1,786 / 2,202 / 1,724 files, each size-checked after upload.

**Comparability caveat.** Upstream pools all 128 positions without the attention mask and keeps each tokenizer's default padding side.
- **Last-token differs by family.** Llama and Qwen pad on the right, so "last-token" is a pad/end token at position 127. Gemma pads on the left, so there it is the last real token.
- **Mean pooling includes padding for every model.** The cross-family figure therefore uses mean pooling only, and last-token values are not compared across families.

**Design (budget-limited).**
- **Grid:** logistic regression on all four datasets, at layers 0–8 and every 4th layer after that, with last-token, mean and attention pooling, plus concat at layers 0–5 and every 8th layer.
- **Figure 1 analogue:** SST-2 last-token on the same layers, with the six cheaper probes.
- **Totals:** 220 / 220 / 260 grid fits and 90 / 90 / 108 Figure 1 fits, with zero failed jobs.
- **Duplicate-write check:** the SST-2 last-token LR cells were also in the Figure 1 list and could have been written by both fit processes at once. For each of them, the saved weights reproduce the recorded test accuracy exactly.
- **Selection:** layers and poolings are chosen on upstream's 20% validation split, not on test, with ties going to the shallower layer. "Early" means the first 20% of depth. The Llama rows come from the bf16 rerun grids: 1B every layer and pooling; 3B/8B last-token and mean only at {0, 1, 2, 4, 8, 12, 16, 24} plus the Table 3 layers.

![Depth profiles, mean pooling](../figures/llamas-feelings/extension_depth_profiles.png)

| Model | Layers | SST-2 | IMDB | Rotten T. | Emotion (best, any pooling) | Early-layer best, binary tasks (≤ 20% depth) |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| Qwen3-8B | 36 | L20 (0.57) 0.9385 | L20 (0.57) 0.9494 | L20 (0.57) 0.8856 | L3 concat 0.7895 | 0.8039–0.8890 (L7) |
| Gemma-3-4B-it | 34 | L16 (0.48) 0.9407 | L16 (0.48) 0.9362 | L16 (0.48) 0.8884 | L0 concat 0.7985 | 0.8124–0.8875 (L6) |
| Gemma-3-12B-it | 48 | L20 (0.43) 0.9462 | L24 (0.51) 0.9397 | L20 (0.43) 0.8996 | L0 concat 0.8130 | 0.8246–0.8838 (L8) |
| Llama-3.2-1B | 16 | L10 (0.67) 0.9412 | L8 (0.53) 0.9398 | L8 (0.53) 0.8912 | L1 concat 0.7780 | 0.8143–0.8955 (L3) |
| Llama-3.2-3B | 28 | L14 (0.52) 0.9489 | L13 (0.48) 0.9478 | L13 (0.48) 0.9034 | L4 mean 0.7315 (no concat in grid) | 0.8546–0.9117 (L4–5) |
| Llama-3.1-8B | 32 | L16 (0.52) 0.9506 | L14 (0.45) 0.9555 | L16 (0.52) 0.9137 | L4 mean 0.7135 (no concat in grid) | 0.8490–0.9128 (L4) |

Binary columns are validation-selected over last-token and mean, the pooling set every grid has, given as layer, relative depth (layer / (n − 1)) and test accuracy. Per-cell values: `extension_summary.csv`, `extension_layer_profiles.csv`, `extension_figure1.csv`.

- **Binary sentiment peaks in the middle layers on every architecture.** The validation-selected layer sits at 43–67% of depth for all six models and all three binary datasets.
  - The best early cell (first 20% of depth, any pooling) is 3.6–9.8 pp below the validation-selected cell in every model × dataset (`early_minus_val_selected`).
  - Our Llama replication found the same. Nothing on Qwen or Gemma resembles Table 3's layer 3–5 winners.
  - The paper's "early-to-middle layers" description holds only if "early" is read loosely. The very-early peak does not appear on any of the six models.
- **Emotion peaks at the embedding layer or the first blocks on every architecture, and never beats bag-of-words.**
  - The validation-selected Emotion probe uses layers 0–4 throughout, with concat pooling wherever concat was fitted.
  - Every model stays below the binary unigram LR on raw text (0.8545); the closest is Gemma-3-12B at 0.8130.
  - Gemma's layer 0, its token embeddings, already reaches 0.79–0.81. This is consistent with lexical cues and strengthens the confound noted above.
- **Pooling.** Mean pooling is the validation-selected binary pooling in most cells, as on Llama; concat wins on IMDB for both Gemmas. Last-token is not compared across families (see the caveat).
- **What this does not test:** the twelve-probe search of Table 3 (logistic regression only here), the paper's test-set selection, and masked pooling. A protocol that pools only real tokens would make the cross-family last-token comparison meaningful.

Code: `scripts/llamas_feelings/run_extension.sh setup|smoke|all <model-key>`, then `analyze_extension.py <run_dir> artifacts/llamas-bf16/keep/results`. During this run, the Figure 1 job list still included logistic regression and the driver did not yet check for failed jobs; both are fixed in the script, and the run was checked afterwards. On Gemma-3-12B and Gemma-3-4B, the Figure 1 fits were stopped once the grid finished and resumed with all cores (`fit_probes.py` skips finished jobs). Cost: about $9 on three A100s, plus about $0.10 for a host abandoned while provisioning.

## Files

- Targets: `data/results/llamas-feelings/baseline_targets.csv`.
- Results (bf16 rerun): `table3_bf16_rerun.csv`, `bf16_early_layer_check.csv`, `bf16_layer_profiles.csv`, `bf16_selection.csv`, `bf16_figure1.csv`. Raw per-cell CSVs and logs are under `run/` in each model's bucket folder.
- Results (seed sweep): `table3_seed_sweep.csv` (seeds 42, 1, 2, 3, 4 per Table 3 cell). Raw CSVs, job lists and logs are under `seeds/run/` in each model's bucket folder; probes are under `seeds/seed_<s>/probes/`.
- Results (extension): `extension_summary.csv`, `extension_layer_profiles.csv`, `extension_figure1.csv`; figure `figures/llamas-feelings/extension_depth_profiles.{png,pdf}`. Raw results, job lists, upstream checks and logs are in `run/` under `llamas-feelings/extensions/<model-key>/public/` in the bucket.
- Results (T4 run): `table3_replication.csv`, `table3_selection.csv`, `figure1_replication.csv`, `probe_cells.csv`, `bow_control.csv`, `run_manifest.json` (all in `data/results/llamas-feelings/`).
- Figures: `figures/llamas-feelings/paper_vs_replication.{png,pdf}`, `figures/llamas-feelings/figure1_last_token_sst2.{png,pdf}`.
- Code (bf16 rerun): `scripts/llamas_feelings/run_bf16_rerun.sh setup|smoke|all` (extraction at batch 32, `make_jobs.py <dir> full`, `fit_probes.py`, `package_bucket.py` for the bucket layout), then `analyze_bf16.py <results_dir>`. The run on 29–30 Nov used the earlier version of the driver plus manual restarts of the grid/Figure 1 fits (job lists trimmed as described); the current driver encodes the ordering fix.
- Code (seed sweep): `scripts/llamas_feelings/run_seed_sweep.sh setup|smoke|all <model-key>...` (`fit_probes.py` takes a `seed` column in the job list), then `analyze_seeds.py <results_dir>`.
- Code (T4 run): `scripts/llamas_feelings/`. Run order:
  1. `extract_features.py`. For 1B and 3B: batch sizes 128 and 96, all layers, then `to_layer_major.py`. For 8B: `--fast --batch-size 16 --layers 0,1,2,3,4,8,9,11,12,14,16,24 --last-layers 0,1,2,3,4,6,8,9,10,11,12,14,16,18,20,22,24,26,28,30`.
  2. `make_jobs.py` → `fit_probes.py` → `merge_cells.py` → `analyze.py` → `figures.py` / `md_tables.py`.

  `bow_control.py`, `verify_extract.py` and `build_manifest.py` are run separately. `slice_layers.py` was used only in the superseded 8B run.
- Figure audit: `figstyle.audit` flags every text item as "outside canvas", even on a trivial figure in this environment (matplotlib 3.10). The figures were checked visually instead.
