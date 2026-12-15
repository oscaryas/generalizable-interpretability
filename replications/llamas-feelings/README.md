# LLaMAs Have Feelings Too

[LLaMAs Have Feelings Too](https://arxiv.org/abs/2505.16491). Di Palma et al., ACL 2025.

CODE: [sisinflab/LLM-SentimentProber](https://github.com/sisinflab/LLM-SentimentProber) at `705f714`.

**STATUS:** Table 3 partly reproduced. The early-layer cells for 3B and 8B are not.

## Main Claim

The paper asks whether sentiment is linearly encoded in the hidden states of three Llama instruct models. It pools each layer six ways and fits twelve classifiers on top, each tuned with five Optuna trials. Table 3 reports the best layer, probe and pooling for each model and dataset. The paper concludes that sentiment peaks in early to middle layers and that last-token pooling is not the best choice.

## Run

We ran the authors' extraction and probe training for Llama-3.2-1B, Llama-3.2-3B and Llama-3.1-8B-Instruct on the four datasets shipped with the release. Each of the 36 cells of Table 3 was refitted at the paper's layer, probe and pooling, with seed 42 as released and four more seeds, 1 to 4.

The authors' `main.py` repeats the forward pass for every layer and pooling, so we ran it unchanged only as a small test. The requirements file gives no versions. We used PyTorch 2.6.0, Transformers 4.51.3 and scikit-learn 1.6.1, and pinned the model snapshots.

## Results

Test accuracy for Table 3. Of the 36 cells, 22 are within 0.01 of the paper at seed 42, and 27 under the best of five seeds. The table gives the six early-layer cells that miss under every seed, at seed 42.

| Model | Dataset         | Layer | Probe      | Pooling   |  Paper |   Ours |
| :---- | :-------------- | ----: | :--------- | :-------- | -----: | -----: |
| 8B    | SST-2           |     3 | LR         | concat    | 0.9605 | 0.8462 |
| 8B    | IMDB            |     4 | Kernel SVM | concat    | 0.9579 | 0.8810 |
| 3B    | SST-2           |     5 | Kernel SVM | concat    | 0.9594 | 0.8847 |
| 3B    | IMDB            |     4 | LR         | attention | 0.9523 | 0.8987 |
| 3B    | Rotten Tomatoes |     3 | LR         | concat    | 0.9090 | 0.8086 |
| 3B    | Rotten Tomatoes |     3 | CNN        | mean      | 0.9071 | 0.7608 |

These are the paper's best binary-sentiment cells. In our runs the best logistic regression for these datasets sits at layers 13 to 16 and comes within 0.008 of the paper's early-layer score. Two more cells miss under every seed, 8B Rotten Tomatoes at layer 9 and 1B Emotion at layer 10. On Emotion, a unigram baseline on the raw text scores 0.8545, above our validation-selected logistic regression for every model.

## Generalization

We ran the same extraction on three newer models, with logistic regression only and the layer chosen on the validation split. Each cell gives the chosen layer and its test accuracy.

| Model                 | SST-2       | IMDB        | Rotten Tomatoes |
| :-------------------- | :---------- | :---------- | :-------------- |
| Llama-3.2-1B-Instruct | L10, 0.9412 | L8, 0.9398  | L8, 0.8912      |
| Llama-3.2-3B-Instruct | L14, 0.9489 | L13, 0.9478 | L13, 0.9034     |
| Llama-3.1-8B-Instruct | L16, 0.9506 | L14, 0.9555 | L16, 0.9137     |
| Qwen3-8B              | L20, 0.9385 | L20, 0.9494 | L20, 0.8856     |
| Gemma-3-4B-IT         | L16, 0.9407 | L16, 0.9362 | L16, 0.8884     |
| Gemma-3-12B-IT        | L20, 0.9462 | L24, 0.9397 | L20, 0.8996     |

On all six models the chosen layer sits at 43% to 67% of depth, and the best cell in the first 20% of depth is 3.6 to 9.8 points lower. The early peak of Table 3 does not appear on any of them.

## Changes To Original Code

The authors' files stay unchanged, and our wrappers apply these changes when they run them.

- Run one forward pass per batch and call their pooling function on the cached output. The features are bit-identical.
- Seed every probe job and fit the CNN and BiLSTM probes on the CPU.
- Copy Gemma-3's layer count and hidden size to the top-level config, where their code reads them.
