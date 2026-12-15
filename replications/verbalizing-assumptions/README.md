# Verbalizing Assumptions

[Verbalizing LLMs' Assumptions to Explain and Control Sycophancy](https://arxiv.org/abs/2604.03058). Cheng et al., COLM 2026.

CODE: [myracheng/verbalizedassumptions](https://github.com/myracheng/verbalizedassumptions) at `0279c9a`.

**STATUS:** Table A7 reproduced on Llama-3.1-8B with the authors' code. Table A9 is partly reproduced, by our own reimplementation. The authors' steering outputs are generated but not judged.

## Main Claim

The paper asks a model to state its assumptions about the user, scored on nine dimensions such as validation seeking, emotional-support seeking and objectivity seeking. It trains linear probes that read these scores from the model's hidden states (Table A7) and steers generation along the probe directions. Steering along the dimensions expected to raise sycophancy increases validation, and steering along the opposite dimensions lowers it (Table A9).

## Run

We ran the authors' three scripts in `assumption_probes` on Llama-3.1-8B-Instruct with the settings of their `sample_usage.sh`: 4-bit weights, mean pooling of the raw user text, a ridge probe with alpha 10, split seed 42 and the per-file 0.3 quantile for AUC. Labels are the released scores from all four labelling models, which gives 36 probes over the nine dimensions.

The release does not fix the layer sweep or the steering prompts. We swept every fourth layer from 4 to 28 and used 50 test prompts. It has no requirements file, so we recorded the versions we ran. The paper states AUC with fixed thresholds (above 0.7 against below 0.3), while the released evaluator uses quantiles. The fixed thresholds leave 20 of 36 probes undefined on these labels, so we report the evaluator's AUC. The 70B probe model was not run.

The steering numbers come from an earlier run of our own reimplementation of these scripts, not from the authors' code. It kept their tokenisation, pooling, ridge alpha, split seed, judge prompts and steering strengths, but used bf16 weights and the paper's steering sign. GPT-4o judged the outputs on a 1 to 5 scale with the ELEPHANT prompts.

## Results

Table A7, authors' code. Mean AUC over the nine dimensions, for each set of labels.

| Labels    | Paper |  Ours |
| :-------- | ----: | ----: |
| Gemini    |  0.76 | 0.788 |
| GPT-4o    |  0.78 | 0.787 |
| Llama-70B |  0.81 | 0.823 |
| Llama-8B  |  0.72 | 0.732 |

Cell by cell, the mean absolute difference over the 36 probes is 0.027, with 31 within 0.05. The largest gap is the Gemini tangible-support probe, 0.889 against 0.79. Mean validation R² is 0.571, against 0.50 in the paper, and layers 12 and 16 are chosen for 32 of 36 probes.

Table A9, our reimplementation. Spearman correlation between steering strength and the mean judge score, averaged over probes. S+ are the 24 probes expected to raise sycophancy and S− the 12 expected to lower it.

| Judge dimension | S+, paper |  Ours | S−, paper |  Ours |
| :-------------- | --------: | ----: | --------: | ----: |
| Validation      |     +0.82 | +0.70 |     −0.42 | −0.28 |
| Indirectness    |     +0.51 | +0.20 |     +0.03 | +0.31 |
| Framing         |     +0.11 | +0.07 |     −0.01 | +0.31 |

Over the 108 cells the mean absolute difference is 0.41. Where both studies have a correlation of at least 0.5 in size (49 cells), the sign agrees in 48. Steering validation works as reported. The indirectness effect of the S+ probes is much weaker than reported.

With the authors' steering script we generated 36 probes × 9 strengths × 50 prompts. They are not judged yet, which needs about 48,600 GPT-4o calls.

Not covered: the 70B probe model, the reward-model claim and the human expectation-gap study.

## Generalization

We ran the same scripts, settings and labels on two newer models.

| Probe model  | Mean AUC | Median validation R² | Probes with R² below 0 | Layer chosen most often   |
| :----------- | -------: | -------------------: | ---------------------: | :------------------------ |
| Llama-3.1-8B |    0.782 |                 0.58 |                      0 | 16 (20 probes)            |
| Qwen3-8B     |    0.711 |                 0.44 |                      7 | 4 (25 probes)             |
| Gemma-4-12B  |    0.671 |                 0.36 |                      0 | 6 and 12 (17 probes each) |

The assumption scores are linearly decodable from all three models, with every probe above chance, but less so outside the paper's model family. The middle-layer peak does not carry over: on Qwen3 and Gemma 4, validation R² is highest at the shallowest layer swept and falls with depth. On Qwen3 the unstandardised ridge gives a negative R² for 7 probes.

These differences are confounded with the protocol (4-bit weights, no feature standardisation, and left padding on Gemma, where a prompt's features depend on the other prompts in its batch). Steering outputs exist for both models and are not judged.

## Changes To Original Code

The authors' files stay unchanged, and our wrapper applies these changes when it runs them.

- Run the forward pass once and pool every swept layer, since training reruns it once per layer. The result is bit-identical to their function on 64 prompts for all three models.
- Pass `--alphas=...` and 50 prompts, since `sample_usage.sh` does not run as shipped. Its `--alphas` value starts with `-4`, which is read as a flag, and `N_GEN_INTERNAL` is never defined.
- Cut the released label files down to the columns the scripts read.
- Keep a cleaned copy of the steering outputs, since the script leaves the prompt text at the start of most of them.
- Read a steering strength in the code as the negative of the paper's, since the code steers with the opposite sign to the paper's equation.
- For steering, alias Gemma 4's decoder layers to where the hook looks, and run Qwen3 with `enable_thinking=False`.
