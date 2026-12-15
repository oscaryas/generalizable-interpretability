# LLaMAs Have Feelings Too

[LLaMAs Have Feelings Too](https://arxiv.org/abs/2505.16491). Di Palma et al., ACL 2025.

CODE: [sisinflab/LLM-SentimentProber](https://github.com/sisinflab/LLM-SentimentProber) at `705f714`.

**STATUS:** Table 3 partly reproduced, with 27 of 36 cells within 0.01 under some seed. The early-layer best cells for 3B and 8B are not reproduced.

## Main Claim

The paper probes the hidden states of three instruction-tuned Llama models for sentiment. It pools each layer six ways and fits twelve classifiers on top, each tuned with five Optuna trials. It claims that binary sentiment and six-way emotion are linearly decodable, with peaks in early to middle layers, and that last-token pooling is not the best choice (Table 3, Figure 1).

## Run

We ran the authors' extraction and probe-training code on Llama-3.2-1B, Llama-3.2-3B and Llama-3.1-8B-Instruct, with the datasets shipped in the repository (SST-2, reduced IMDB, Rotten Tomatoes and reduced Emotion). Each of the 36 cells of Table 3 was refitted at the paper's layer, probe and pooling: five Optuna trials on an 80/20 split of the train set, a refit on the full train set, and test accuracy. Features were extracted in bf16 at the authors' batch size of 32. We used the release's seed 42 and four more seeds, 1 to 4.

The authors' `main.py` reruns the full forward pass for every layer and pooling, about 190 passes over 14,000 texts for the 8B model, so we ran it unchanged only as a small test. The requirements file gives no versions, so we pinned versions from the release date and the model snapshots. The full grid of 12 probes, 6 poolings and every layer was not run. SentriLlama (Table 4) is out of scope.

## Results

Test accuracy on the 36 cells of Table 3.

| Run                | Within 0.001 of the paper | Within 0.01 |
| :----------------- | ------------------------: | ----------: |
| Seed 42            |                        17 |          22 |
| Best of five seeds |                        22 |          27 |

At seed 42 the median absolute difference is 0.0016. Six paper cells are matched to four decimals by seed 42 and by none of the other seeds.

Eight cells miss under every seed:

| Model | Dataset         | Layer | Probe        | Pooling   |  Paper | Range over 5 seeds |
| :---- | :-------------- | ----: | :----------- | :-------- | -----: | :----------------- |
| 8B    | SST-2           |     3 | LR           | concat    | 0.9605 | 0.8402–0.8528      |
| 8B    | IMDB            |     4 | SVM (kernel) | concat    | 0.9579 | 0.8285–0.8907      |
| 8B    | Rotten Tomatoes |     9 | MLP          | mean      | 0.9203 | 0.8705–0.8912      |
| 3B    | Rotten Tomatoes |     3 | CNN          | mean      | 0.9071 | 0.6867–0.7608      |
| 3B    | Rotten Tomatoes |     3 | LR           | concat    | 0.9090 | 0.7946–0.8105      |
| 3B    | SST-2           |     5 | SVM (kernel) | concat    | 0.9594 | 0.8715–0.8918      |
| 3B    | IMDB            |     4 | LR           | attention | 0.9523 | 0.8803–0.9059      |
| 1B    | Emotion         |    10 | LightGBM     | max       | 0.7880 | 0.3265–0.6400      |

Six of these are the paper's best binary-sentiment cells at layers 3 to 5. An earlier fp16 run on different hardware gave the same values within 0.004, so extraction settings do not explain them. In our runs the best logistic-regression cell for each dataset sits at layers 13 to 16 and comes within 0.008 of the paper's early-layer number.

Figure 1 is recovered in shape, and its marked 3B and 8B cells in value. On Emotion, a unigram logistic regression on the raw text scores 0.8545, above the validation-selected probe for every model.

## Generalization

We ran the same extraction code on three newer models, with logistic regression only. The layer and pooling are chosen on the validation split. Each cell gives the chosen layer and its test accuracy.

| Model          | Layers | SST-2       | IMDB        | Rotten Tomatoes |
| :------------- | -----: | :---------- | :---------- | :-------------- |
| Qwen3-8B       |     36 | L20, 0.9385 | L20, 0.9494 | L20, 0.8856     |
| Gemma-3-4B-it  |     34 | L16, 0.9407 | L16, 0.9362 | L16, 0.8884     |
| Gemma-3-12B-it |     48 | L20, 0.9462 | L24, 0.9397 | L20, 0.8996     |
| Llama-3.2-1B   |     16 | L10, 0.9412 | L8, 0.9398  | L8, 0.8912      |
| Llama-3.2-3B   |     28 | L14, 0.9489 | L13, 0.9478 | L13, 0.9034     |
| Llama-3.1-8B   |     32 | L16, 0.9506 | L14, 0.9555 | L16, 0.9137     |

Binary sentiment peaks in the middle layers on every model: the chosen layer sits at 43% to 67% of depth. The best cell in the first 20% of depth is 3.6 to 9.8 points lower in every case, so the paper's very early peak does not appear on any of the six models. Emotion peaks at layers 0 to 4 on every model and stays below the unigram baseline.

Last-token values are not compared across families. The authors' code keeps each tokenizer's default padding side, so the last token is a pad token for Llama and Qwen and a real token for Gemma.

## Changes To Original Code

The authors' files stay unchanged, and our wrappers apply these changes when they run them.

- Run one forward pass per batch, then call the authors' pooling function for every layer and pooling on the cached output. The result is bit-identical to their unchanged extraction on 72 of 72 checks.
- Feed the cached features to the authors' trainer, seed every job and fit the CNN and BiLSTM probes on the CPU. Their workers run on the GPU and are never re-seeded.
- Copy Gemma-3's layer count and hidden size from its text config to where the authors' code reads them. Qwen3 needs no change.
