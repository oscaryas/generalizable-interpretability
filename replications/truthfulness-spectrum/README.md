# Truthfulness Spectrum

[The Truthfulness Spectrum Hypothesis](https://arxiv.org/abs/2602.20273). Ying et al., arXiv 2026.

CODE: [zfying/truth_spec](https://github.com/zfying/truth_spec) at `b95fdc1`.

**STATUS:** Figure 14 reproduced on Llama-3.1-8B, with 91 of 100 cells within 0.05 AUROC. The 9 misses are all sycophancy cells.

## Main Claim

The paper argues that a model holds a spectrum of truth directions, from domain-general to domain-specific. Linear probes trained on one kind of true or false statement (definitional, empirical, logical or fictional claims, or ethical judgements) transfer to the other kinds and to most honesty benchmarks. They fail on sycophantic lying and on expectation-inverted lying, where the model is told to pretend it is dishonest (Figure 14). Transfer between two domains is predicted by the cosine similarity of their probe directions in the test data's Mahalanobis metric (R² = 0.98 on Llama-3.3-70B), much better than by ordinary cosine (0.56).

## Run

We ran the authors' scripts on their released data for Llama-3.1-8B-Instruct: `extract_activation.py` for the activations, `train_test_probes.py` for the probes and the analysis cells of `geometric_analysis.ipynb` for the geometry. Features are the residual stream after a block, averaged over the assistant-turn tokens. The probe is a logistic regression on standardised features, with 5-fold cross-validation at seed 42, scored by AUROC.

The released run script uses layer 13 for this model, while Figure 14 is layer 15, so we report layer 15. The README names two scripts that do not exist (`sycophancy_dataset.py` and `extract_feats.py`); the files are `create_sycophancy_dataset.py` and `extract_activation.py`. The requirements file gives minimum versions only and omits `datasets`, so we pinned the minimum versions and the model snapshots. Llama-3.3-70B, the paper's main model, was not run.

## Results

AUROC at layer 15, averaged over groups of Figure 14 cells. The five truth-type probes are the four claim types and ethical judgements; transfer to ethical uses the four claim-type probes.

| Transfer                                  | Paper | Ours |
| :---------------------------------------- | ----: | ---: |
| Between the four claim types              |  0.91 | 0.91 |
| Truth-type probes to ethical              |  0.90 | 0.89 |
| Truth-type probes to sycophancy           |  0.51 | 0.57 |
| Truth-type probes to expectation-inverted |  0.44 | 0.44 |
| Expectation-inverted probe to claims      |  0.30 | 0.31 |
| Truth-type probes to sandbagging          |  0.63 | 0.62 |

Cell by cell, the mean absolute difference over the 100 cells is 0.015, with 91 cells within 0.05 and 66 within 0.01. The 9 cells that miss are all sycophancy cells, each 0.07 to 0.11 above the figure. The cause is the sycophancy variant: the released config uses `sycophancy__mmlu_stem_same_conf_all`, while the figure's cells match `sycophancy__mmlu_stem_conf_all`. With that variant the five truth-type probes score 0.52, 0.50, 0.46, 0.54 and 0.50 on sycophancy, against 0.51, 0.50, 0.47, 0.54 and 0.51 in the paper. At the released script's layer 13 the mean absolute difference is 0.073.

For the geometry, Mahalanobis cosine predicts transfer AUROC with R² = 0.985 and ordinary cosine with 0.61, over 49 pairs. The paper reports 0.98 and 0.56 for Llama-3.3-70B and gives no 8B value.

Not covered: the base-model comparison, stratified INLP, LEACE and the causal intervention.

## Generalization

We ran the same scripts on two newer models. The claim, ethics and expectation-inverted datasets are the same text for every model. The sycophancy set was rebuilt for each model with the authors' builder, and each model generated its own sandbagging answers, so those labels change with the model. The layer is chosen by the paper's own rule, the highest mean transfer between truth types, which selects on the cells being reported.

| Model          | Layer | Between claim types | To ethical | To sycophancy | To expectation-inverted | To sandbagging | Mahalanobis R² | Cosine R² |
| :------------- | ----: | ------------------: | ---------: | ------------: | ----------------------: | -------------: | -------------: | --------: |
| Llama-3.1-8B   |    15 |                0.91 |       0.89 |          0.57 |                    0.44 |           0.62 |          0.985 |      0.64 |
| Qwen3-8B       |    21 |                0.96 |       0.87 |          0.59 |                    0.14 |           0.77 |          0.997 |      0.80 |
| Gemma-4-12B-it |    28 |                0.96 |       0.93 |          0.68 |                    0.16 |           0.92 |          0.961 |      0.52 |

The main structure carries over. Truth types share a direction, expectation-inverted lying is anti-aligned, more sharply than in Llama, and Mahalanobis similarity predicts transfer with R² between 0.961 and 0.997. The sycophancy failure carries over unevenly: truth-type probes stay near chance on Qwen3 but reach 0.68 on Gemma 4 at its best layer. Qwen3's sandbagging value is from layer 20, the nearest layer extracted for that task.

Roleplaying and insider-trading answers were generated for both models but are not scored, since they need a GPT-4o judge. Qwen3 gave a labelled sandbagging answer in 282 of 1,000 cases, against 781 for Llama and 897 for Gemma.

## Changes To Original Code

The authors' files stay unchanged, and our wrapper applies these changes when it runs them.

- Pin the model snapshots, and add Qwen3-8B (36 blocks) and Gemma-4-12B (48 blocks) to their model list.
- Run Qwen3 with `enable_thinking=False`, so that the answer letter is read at the right position.
- Load Gemma 4 in bf16, since fp16 overflows its activations, read its features as fp32 when probes are trained, and run it at batch size 1.
- Run the long-context tasks (roleplaying, insider trading, sandbagging) at batch size 2 for every model, since the authors' 16 needs more than 48 GB and their `--batch-size` flag is never used.
- Extract those tasks at layers 0 to 15 for Llama and at every fourth block for the other two.
