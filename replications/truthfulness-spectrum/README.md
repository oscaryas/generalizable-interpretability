# Truthfulness Spectrum

[The Truthfulness Spectrum Hypothesis](https://arxiv.org/abs/2602.20273). Ying et al., arXiv 2026.

CODE: [zfying/truth_spec](https://github.com/zfying/truth_spec) at `b95fdc1`.

**STATUS:** Figure 14 reproduced for Llama-3.1-8B. The sycophancy cells differ.

## Main Claim

The paper argues that a model holds a spectrum of truth directions, from domain-general to domain-specific. It trains a logistic regression on residual stream activations, averaged over the assistant's tokens, for five kinds of true and false statements. The probes transfer to each other and to most honesty benchmarks, but fail on sycophantic lying and on expectation-inverted lying, where the model is told to pretend it is dishonest (Figure 14). The Mahalanobis cosine similarity of two probe directions predicts their transfer, with R² of 0.98 on Llama-3.3-70B.

## Run

We ran the authors' `extract_activation.py`, `train_test_probes.py` and `geometric_analysis.ipynb` on their released data for Llama-3.1-8B-Instruct. The probe settings are as released, with standardised features, five-fold cross-validation and seed 42.

The released run script uses layer 13 for this model, while Figure 14 is layer 15, so we used layer 15. The README names two scripts under file names that do not exist, and the requirements file gives minimum versions only. We pinned the model snapshot, which the release leaves open, and used PyTorch 2.8.0, Transformers 4.57.1 and nnsight 0.5.12.

## Results

AUROC for Figure 14 at layer 15, averaged over groups of cells. Truth types are the four claim types and ethical judgements.

| Transfer                            | Paper | Ours |
| :---------------------------------- | ----: | ---: |
| Between the four claim types        |  0.91 | 0.91 |
| Claim types to ethical              |  0.90 | 0.89 |
| Truth types to sycophancy           |  0.51 | 0.57 |
| Truth types to expectation-inverted |  0.44 | 0.44 |
| Expectation-inverted to claim types |  0.30 | 0.31 |
| Truth types to sandbagging          |  0.63 | 0.62 |

Cell by cell, the mean absolute difference over the 100 cells is 0.015, and 91 are within 0.05. The 9 that miss are all sycophancy cells, each 0.07 to 0.11 above the figure. The released config uses a different sycophancy set from the figure, and with the figure's set the five transfer scores are within 0.01 of the paper. Mahalanobis cosine predicts transfer with R² of 0.985, against 0.61 for ordinary cosine.

## Generalization

We ran the same scripts on two newer models, choosing each layer by the paper's rule, the highest mean transfer between truth types. The sycophancy set and the sandbagging answers are rebuilt for each model, so those labels change with the model.

| Model                 | Layer | Between claim types | To sycophancy | To expectation-inverted | To sandbagging | Mahalanobis R² |
| :-------------------- | ----: | ------------------: | ------------: | ----------------------: | -------------: | -------------: |
| Llama-3.1-8B-Instruct |    15 |                0.91 |          0.57 |                    0.44 |           0.62 |          0.985 |
| Qwen3-8B              |    21 |                0.96 |          0.59 |                    0.14 |           0.77 |          0.997 |
| Gemma-4-12B-IT        |    28 |                0.96 |          0.68 |                    0.16 |           0.92 |          0.961 |

Transfer between claim types and the Mahalanobis fit hold on both models, and expectation-inverted lying stays below chance. Sycophancy stays near chance on Qwen3 but reaches 0.68 on Gemma. Qwen3's sandbagging score is from layer 20, the nearest layer extracted. Roleplaying and insider trading are not scored yet, since they need a GPT-4o judge.

## Changes To Original Code

The authors' files stay unchanged, and our wrapper applies these changes when it runs them.

- Pin the model snapshots and add Qwen3-8B and Gemma-4-12B to their model list.
- Turn off Qwen3's thinking mode in the chat template.
- Load Gemma 4 in bf16 and train its probes on fp32 features, since fp16 overflows.
- Use batch size 2 on the long-context tasks, since their `--batch-size` flag is never used.
- Extract the long-context tasks at layers 0 to 15 for Llama and at every fourth layer for the other two.
