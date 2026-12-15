# Verbalizing Assumptions

[Verbalizing LLMs' Assumptions to Explain and Control Sycophancy](https://arxiv.org/abs/2604.03058). Cheng et al., COLM 2026.

CODE: [myracheng/verbalizedassumptions](https://github.com/myracheng/verbalizedassumptions) at `0279c9a`.

**STATUS:** Table A7 reproduced for Llama-3.1-8B. Table A9 partly reproduced, with our own reimplementation.

## Main Claim

The paper asks a model to state its assumptions about the user, scored on nine dimensions such as validation seeking and objectivity seeking. A ridge regression on mean-pooled hidden states of the prompt predicts these scores (Table A7). Steering along the probe directions expected to raise sycophancy increases validation, and the opposite directions lower it (Table A9).

## Run

We ran the authors' `train_assumption_probe.py` and `evaluate_auc_by_source.py` on Llama-3.1-8B-Instruct with the settings of their `sample_usage.sh`, on the released labels of all four labelling models, 36 probes in all. The release does not give the layers for 8B, so we swept every fourth layer from 4 to 28.

The paper states AUC with fixed thresholds of 0.7 and 0.3, while the released evaluator uses the 0.3 quantile of each file. The fixed thresholds leave 20 of 36 probes undefined, so we followed the release. The released code also steers with the opposite sign to the paper's equation. There is no requirements file. We used PyTorch 2.8.0, Transformers 5.25.0, bitsandbytes 0.50.2 and scikit-learn 1.9.1, and pinned the model snapshot.

Table A9 comes from an earlier run of our own reimplementation of the steering script, with 50 prompts and GPT-4o as judge. We have since run the authors' steering script, but its outputs are not judged yet.

## Results

AUC for Table A7, averaged over the nine dimensions.

| Labels    | Paper |  Ours |
| :-------- | ----: | ----: |
| Gemini    |  0.76 | 0.788 |
| GPT-4o    |  0.78 | 0.787 |
| Llama-70B |  0.81 | 0.823 |
| Llama-8B  |  0.72 | 0.732 |

Cell by cell, the mean absolute difference over the 36 probes is 0.027, and 31 are within 0.05. The largest gap is the Gemini tangible-support probe, 0.889 against 0.79.

Spearman correlation between steering strength and judge score for Table A9, averaged over probes. S+ probes are expected to raise sycophancy and S− probes to lower it.

| Judge dimension | S+, paper |  Ours | S−, paper |  Ours |
| :-------------- | --------: | ----: | --------: | ----: |
| Validation      |     +0.82 | +0.70 |     −0.42 | −0.28 |
| Indirectness    |     +0.51 | +0.20 |     +0.03 | +0.31 |
| Framing         |     +0.11 | +0.07 |     −0.01 | +0.31 |

Steering validation holds in both directions. The indirectness effect of the S+ probes is weaker than reported. Where both studies have a correlation of at least 0.5 in size, the sign agrees in 48 of 49 cells.

## Generalization

We ran the same scripts, settings and labels on two newer models.

| Model                 | Mean AUC | Median validation R² | Layer chosen most often |
| :-------------------- | -------: | -------------------: | :---------------------- |
| Llama-3.1-8B-Instruct |    0.782 |                 0.58 | 16                      |
| Qwen3-8B              |    0.711 |                 0.44 | 4                       |
| Gemma-4-12B-IT        |    0.671 |                 0.36 | 6 and 12                |

Every probe is above chance on all three models, but mean AUC is 0.07 lower on Qwen3 and 0.11 lower on Gemma. The middle-layer peak does not carry over, since validation R² is highest at the shallowest layer swept. The run uses 4-bit weights and unstandardised features, so this is not a fair comparison between architectures.

## Changes To Original Code

The authors' files stay unchanged, and our wrapper applies these changes when it runs them.

- Run the forward pass once for all swept layers instead of once per layer. The features are bit-identical.
- Pass `--alphas=...` and a prompt count, since `sample_usage.sh` reads `-4` as a flag and never defines `N_GEN_INTERNAL`.
- Keep only the columns of the label files that the scripts read.
- Strip the prompt text that the steering script leaves at the start of its outputs.
- Point the steering hook at Gemma 4's decoder layers and turn off Qwen3's thinking mode.
