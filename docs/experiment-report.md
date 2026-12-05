# Experiment report

This report covers 117 training runs in six experiments. Each experiment asks
one question, changes one part of the setup, and keeps the best answer for the
next experiment.

## Setup

**Data.** 9232 training and 1154 validation sentences in English, French and
German. 72% of the training sentences are acceptable (label 1), so the
unacceptable class is the minority. French and German have only 21 and 19
unacceptable validation sentences, so per-language scores are noisy and are
not used for decisions.

**Final pipeline.**

- Tokenizer: word-level, vocabulary 4000 (words seen at least twice), Unicode
  NFC, case kept. A language token (`[EN]`, `[FR]`, `[DE]`) is prepended.
  Sequences are padded or cut to 64 tokens.
- Model: embedding (128) → dropout 0.3 → bidirectional LSTM (128 per
  direction, packed so padding is skipped) → max-pooling over real tokens →
  dropout 0.3 → linear layer. 776,706 parameters.
- Training: Adam (AdamW with weight decay 0), learning rate 1e-3, batch 32,
  cross-entropy weighted by inverse class frequency, gradient clipping at 1.0.
  Early stopping on validation macro F1 with patience 5; the weights of the
  best epoch are restored.

**Metrics.**

- *val F1*: macro F1 over the whole validation split. All decisions use it.
- *run_test F1*: macro F1 averaged over batches of 32, which is the number
  the evaluation script prints. It is noisier than val F1.

**How large is the noise?** Every setting runs with seeds 0, 1 and 2, and the
tables show mean ± standard deviation. The same setting with the same seeds
also gave different results in different experiments. Non-deterministic
operations on Apple MPS are a likely cause, but this was not tested. The final
setting ran four times (in experiments 2, 3, 4 and 5): the three-seed means of val F1 were 0.5942, 0.5947, 0.5982 and 0.6024.
Over all 12 runs: val F1 0.5974 ± 0.0068, run_test F1 0.5906 ± 0.0113.

So a difference below about 0.02 is not taken as real, unless it points the
same way in every seed or in two separate experiments.

## Experiment 0: baseline and word order

Bag of embeddings (mean of the word vectors, then an MLP, so word order is
lost) against the BiLSTM. BPE tokenizer, vocabulary 4000.

| setting | runs | parameters | val F1 | run_test F1 | EN | FR | DE | best epoch |
|---|---|---|---|---|---|---|---|---|
| p0-bilstm | 3 | 776,706 | 0.5804 ± 0.0097 | 0.5784 ± 0.0176 | 0.5743 ± 0.0191 | 0.6032 ± 0.0445 | 0.4969 ± 0.0342 | 11.3 |
| p0-bow | 3 | 528,770 | 0.5699 ± 0.0086 | 0.5625 ± 0.0185 | 0.5613 ± 0.0116 | 0.6252 ± 0.0131 | 0.4767 ± 0.0075 | 8.0 |

The BiLSTM is ahead by about 0.01 val F1, about one standard deviation. The
seed alone moved run_test F1 by up to 0.035 (0.5601 to 0.5952 for the BiLSTM),
which is why every later setting runs with three seeds.

## Experiment 1: regularization

The BiLSTM reaches train F1 0.87 while val F1 stops near 0.58, so it
overfits. Grid: dropout {0.3, 0.5} × weight decay {0, 0.01, 0.1} × embedding
size {64, 128}, then dropout {0.0, 0.1} at the best weight decay and
embedding size.

| setting | runs | parameters | val F1 | run_test F1 | EN | FR | DE | best epoch |
|---|---|---|---|---|---|---|---|---|
| p1-d0.0-wd0-e128 | 3 | 776,706 | 0.5902 ± 0.0084 | 0.5862 ± 0.0127 | 0.5856 ± 0.0089 | 0.6183 ± 0.0063 | 0.4863 ± 0.0186 | 4.7 |
| p1-d0.3-wd0-e128 | 3 | 776,706 | 0.5813 ± 0.0067 | 0.5849 ± 0.0071 | 0.5753 ± 0.0080 | 0.6170 ± 0.0237 | 0.4793 ± 0.0070 | 13.7 |
| p1-d0.1-wd0-e128 | 3 | 776,706 | 0.5783 ± 0.0066 | 0.5814 ± 0.0090 | 0.5700 ± 0.0048 | 0.6059 ± 0.0252 | 0.5119 ± 0.0138 | 7.7 |
| p1-d0.3-wd0.1-e128 | 3 | 776,706 | 0.5777 ± 0.0093 | 0.5704 ± 0.0184 | 0.5670 ± 0.0145 | 0.6170 ± 0.0067 | 0.5031 ± 0.0348 | 8.3 |
| p1-d0.3-wd0.01-e64 | 3 | 455,170 | 0.5746 ± 0.0119 | 0.5600 ± 0.0245 | 0.5683 ± 0.0252 | 0.5974 ± 0.0371 | 0.4694 ± 0.0393 | 16.3 |
| p1-d0.3-wd0-e64 | 3 | 455,170 | 0.5704 ± 0.0030 | 0.5684 ± 0.0086 | 0.5588 ± 0.0018 | 0.6333 ± 0.0299 | 0.4724 ± 0.0002 | 11.7 |
| p1-d0.3-wd0.01-e128 | 3 | 776,706 | 0.5691 ± 0.0085 | 0.5675 ± 0.0134 | 0.5564 ± 0.0118 | 0.5984 ± 0.0147 | 0.4803 ± 0.0214 | 5.3 |
| p1-d0.5-wd0.1-e128 | 3 | 776,706 | 0.5655 ± 0.0203 | 0.5586 ± 0.0276 | 0.5482 ± 0.0341 | 0.6168 ± 0.0422 | 0.5100 ± 0.0068 | 12.0 |
| p1-d0.3-wd0.1-e64 | 3 | 455,170 | 0.5646 ± 0.0100 | 0.5543 ± 0.0182 | 0.5506 ± 0.0138 | 0.6045 ± 0.0428 | 0.4747 ± 0.0288 | 11.0 |
| p1-d0.5-wd0.01-e128 | 3 | 776,706 | 0.5603 ± 0.0184 | 0.5481 ± 0.0167 | 0.5406 ± 0.0333 | 0.6260 ± 0.0449 | 0.4852 ± 0.0229 | 10.3 |
| p1-d0.5-wd0-e128 | 3 | 776,706 | 0.5591 ± 0.0209 | 0.5461 ± 0.0199 | 0.5378 ± 0.0411 | 0.5728 ± 0.1051 | 0.4668 ± 0.0359 | 11.0 |
| p1-d0.5-wd0.1-e64 | 3 | 455,170 | 0.5462 ± 0.0066 | 0.5260 ± 0.0058 | 0.5237 ± 0.0086 | 0.6279 ± 0.0149 | 0.4606 ± 0.0134 | 12.0 |
| p1-d0.5-wd0-e64 | 3 | 455,170 | 0.5387 ± 0.0080 | 0.5186 ± 0.0072 | 0.5152 ± 0.0139 | 0.6262 ± 0.0171 | 0.4676 ± 0.0298 | 10.3 |
| p1-d0.5-wd0.01-e64 | 3 | 455,170 | 0.5362 ± 0.0072 | 0.5157 ± 0.0057 | 0.5102 ± 0.0141 | 0.6228 ± 0.0249 | 0.4915 ± 0.0141 | 10.0 |

- Dropout 0.5 is worse than 0.3 in all six paired settings (about −0.022).
  At 0.5 half of every word vector is dropped, which can hide the one word
  that makes a sentence unacceptable.
- Embedding size 64 is worse than 128 in five of six pairs.
- Weight decay has no consistent effect.
- Dropout 0.0, 0.1 and 0.3 are within noise. Without dropout the best epoch
  comes much earlier (4.7 against 13.7): dropout slows overfitting but does
  not raise the peak. Early stopping does most of the work.

Kept: dropout 0.3, weight decay 0, embedding 128. Dropout 0.3 was chosen over
0.0 for its smaller spread and its later, flatter peak.

## Experiment 2: tokenizer

Word-level against BPE at the same vocabulary size (4000), BPE at three
sizes, then word-level at three sizes.

| setting | runs | parameters | val F1 | run_test F1 | EN | FR | DE | best epoch |
|---|---|---|---|---|---|---|---|---|
| p2-word-4000 | 3 | 776,706 | 0.5982 ± 0.0037 | 0.5892 ± 0.0058 | 0.5902 ± 0.0082 | 0.6060 ± 0.0297 | 0.5430 ± 0.0335 | 11.3 |
| p2-word-2000 | 3 | 520,706 | 0.5904 ± 0.0045 | 0.5874 ± 0.0067 | 0.5790 ± 0.0016 | 0.6556 ± 0.0193 | 0.5039 ± 0.0399 | 7.0 |
| p2-word-8000 | 3 | 869,634 | 0.5842 ± 0.0041 | 0.5708 ± 0.0033 | 0.5612 ± 0.0052 | 0.6641 ± 0.0266 | 0.5603 ± 0.0281 | 4.3 |
| p2-bpe-8000 | 3 | 1,283,458 | 0.5808 ± 0.0091 | 0.5806 ± 0.0087 | 0.5778 ± 0.0160 | 0.5878 ± 0.0135 | 0.4964 ± 0.0189 | 12.7 |
| p2-bpe-4000 | 3 | 776,706 | 0.5786 ± 0.0072 | 0.5708 ± 0.0163 | 0.5690 ± 0.0162 | 0.6204 ± 0.0223 | 0.4912 ± 0.0394 | 7.3 |
| p2-bpe-2000 | 3 | 520,706 | 0.5768 ± 0.0064 | 0.5689 ± 0.0052 | 0.5634 ± 0.0033 | 0.6093 ± 0.0392 | 0.5371 ± 0.0300 | 6.3 |

Unknown-word rate on the validation split:

| tokenizer | vocabulary | tokens per sentence | `[UNK]` tokens | sentences with `[UNK]` (EN / FR / DE) |
|---|---|---|---|---|
| word-2000 | 2000 | 8.8 | 15.3% | 62% / 75% / 94% |
| word-4000 | 4000 | 8.8 | 8.9% | 41% / 50% / 79% |
| word-8000 | 4726 | 8.8 | 7.5% | 36% / 46% / 68% |
| bpe-4000 | 4000 | 10.7 | 0.0% | 0% / 0% / 0% |

- Word-level 4000 beats BPE: in this experiment its three runs score above all
  nine BPE runs, and it wins seed by seed against BPE of the same size. Pooled
  over all experiments, the word-level setting has val F1 0.5974 ± 0.0068 (12
  runs) and the same model with BPE 4000 has 0.5801 ± 0.0070 (9 runs); the two
  ranges overlap slightly (one BPE run is above the worst word-level run).
- A request for 8000 words gives 4726, all words seen at least twice. The
  726 extra words occur only two or three times. Adding them lowers both
  metrics in every seed, and the best epoch comes earlier (4.3 against 11.3).
- Halving the vocabulary to 2000 changes little, although 15% of the tokens
  become `[UNK]`.

Interpretation (a hypothesis, not tested further): acceptability depends
mostly on frequent words (articles, auxiliaries, agreement endings), which
stay in the vocabulary. A rare word gets its own vector from two or three
sentences, which invites memorization; mapped to `[UNK]`, it shares one
vector learned from thousands of sentences. BPE keeps every rare word
distinct.

Kept: word-level, vocabulary 4000.

## Experiment 3: capacity and learning rate

Hidden size {64, 128, 256} × LSTM layers {1, 2} at learning rate 1e-3, then
learning rate {3e-4, 3e-3} at hidden 128 and one layer.

| setting | runs | parameters | val F1 | run_test F1 | EN | FR | DE | best epoch |
|---|---|---|---|---|---|---|---|---|
| p3-h256-l1-lr1e-3 | 3 | 1,303,554 | 0.5957 ± 0.0096 | 0.5894 ± 0.0198 | 0.5863 ± 0.0144 | 0.6118 ± 0.0471 | 0.5335 ± 0.0221 | 10.3 |
| p3-h128-l1-lr1e-3 | 3 | 776,706 | 0.5942 ± 0.0041 | 0.5816 ± 0.0044 | 0.5840 ± 0.0063 | 0.6149 ± 0.0169 | 0.5344 ± 0.0193 | 8.0 |
| p3-h64-l2-lr1e-3 | 3 | 710,914 | 0.5914 ± 0.0134 | 0.5831 ± 0.0204 | 0.5778 ± 0.0250 | 0.6248 ± 0.0515 | 0.5269 ± 0.0062 | 11.0 |
| p3-h128-l1-lr3e-3 | 3 | 776,706 | 0.5881 ± 0.0052 | 0.5861 ± 0.0137 | 0.5760 ± 0.0104 | 0.6007 ± 0.0249 | 0.5451 ± 0.0298 | 7.3 |
| p3-h256-l2-lr1e-3 | 3 | 2,880,514 | 0.5864 ± 0.0029 | 0.5841 ± 0.0125 | 0.5727 ± 0.0089 | 0.6359 ± 0.0469 | 0.5298 ± 0.0273 | 6.3 |
| p3-h128-l2-lr1e-3 | 3 | 1,171,970 | 0.5862 ± 0.0045 | 0.5772 ± 0.0076 | 0.5744 ± 0.0054 | 0.5972 ± 0.0185 | 0.5539 ± 0.0350 | 8.0 |
| p3-h64-l1-lr1e-3 | 3 | 611,586 | 0.5862 ± 0.0083 | 0.5777 ± 0.0046 | 0.5760 ± 0.0138 | 0.6068 ± 0.0254 | 0.5348 ± 0.0289 | 13.0 |
| p3-h128-l1-lr3e-4 | 3 | 776,706 | 0.5745 ± 0.0090 | 0.5612 ± 0.0075 | 0.5575 ± 0.0168 | 0.5783 ± 0.1007 | 0.5202 ± 0.0219 | 7.3 |

- Capacity has no effect: 612k to 2.88M parameters stay within 0.01 val F1.
  A second layer helps in none of the three sizes beyond noise; at hidden 64
  and 256 it makes the peak come earlier.
- Hidden 256 has the highest mean but more than twice the spread of hidden
  128, and one lucky seed carries its mean.
- Learning rate 3e-4 is worse in every seed. It may be cut short by early
  stopping with patience 5; this was not checked. 3e-3 is within noise of
  1e-3.

Kept: hidden 128, one layer, learning rate 1e-3.

## Experiment 4: ablations

Each setting removes one part of the final pipeline.

| setting | runs | parameters | val F1 | run_test F1 | EN | FR | DE | best epoch |
|---|---|---|---|---|---|---|---|---|
| p4-full | 3 | 776,706 | 0.6024 ± 0.0123 | 0.6046 ± 0.0113 | 0.5940 ± 0.0181 | 0.6080 ± 0.0063 | 0.5543 ± 0.0472 | 14.7 |
| p4-no-language-token | 3 | 776,706 | 0.5972 ± 0.0095 | 0.5971 ± 0.0080 | - | - | - | 13.0 |
| p4-no-class-weights | 3 | 776,706 | 0.5899 ± 0.0054 | 0.5879 ± 0.0078 | 0.5813 ± 0.0067 | 0.6264 ± 0.0242 | 0.5471 ± 0.0168 | 12.0 |
| p4-bow | 3 | 528,770 | 0.5861 ± 0.0034 | 0.5785 ± 0.0079 | 0.5679 ± 0.0080 | 0.6343 ± 0.0232 | 0.5489 ± 0.0086 | 8.0 |

Compared with the 12 runs of the final setting (val F1 0.5974):

- Language token: no effect (0.5972). Word-level tokens already show the
  language. It is kept because it costs nothing.
- Class weights: about −0.008, within noise. Without them the model calls
  74–79% of the sentences acceptable (the true rate is 73%); with them,
  64–69%. Macro F1 rewards finding more of the minority class.
- Word order (bag of embeddings): about −0.012. Its best run (0.5899) is
  barely above the worst run of the final setting (0.5888), and experiment 0
  found the same gap with BPE. This is the most reliable of the ablation
  effects.

## Experiment 5: other architectures

GRU, 1D CNN (filters over word 2-, 3- and 4-grams, then max-pooling) and a
Transformer encoder (4 heads, learned position embeddings, pre-LayerNorm),
all with the final tokenizer and training settings.

| setting | runs | parameters | val F1 | run_test F1 | EN | FR | DE | best epoch |
|---|---|---|---|---|---|---|---|---|
| p5-bilstm | 3 | 776,706 | 0.5947 ± 0.0028 | 0.5868 ± 0.0089 | 0.5846 ± 0.0026 | 0.5981 ± 0.0243 | 0.5491 ± 0.0441 | 9.0 |
| p5-bigru | 3 | 710,658 | 0.5942 ± 0.0173 | 0.5827 ± 0.0279 | 0.5829 ± 0.0212 | 0.6140 ± 0.0361 | 0.5459 ± 0.0186 | 10.0 |
| p5-cnn | 3 | 660,610 | 0.5918 ± 0.0068 | 0.5880 ± 0.0156 | 0.5800 ± 0.0084 | 0.6567 ± 0.0205 | 0.5316 ± 0.0079 | 5.7 |
| p5-transformer-lr3e-4 | 3 | 628,482 | 0.5843 ± 0.0142 | 0.5820 ± 0.0217 | 0.5645 ± 0.0234 | 0.5769 ± 0.1179 | 0.5529 ± 0.0756 | 8.7 |
| p5-transformer-lr1e-3 | 3 | 628,482 | 0.5835 ± 0.0018 | 0.5791 ± 0.0140 | 0.5707 ± 0.0083 | 0.6421 ± 0.0495 | 0.5206 ± 0.0517 | 12.3 |

- BiLSTM, BiGRU and CNN are within 0.003 of each other. The BiLSTM has by far
  the smallest spread; one seed of the BiGRU (val F1 0.6130) carries its mean.
- The Transformer trails by about 0.01, at the level of the order-blind bag of
  embeddings, at both learning rates. A possible reason (not tested): 9k
  sentences are too few to learn useful position embeddings from scratch,
  so the model sees little of the word order.
- The non-BiLSTM models use the hyperparameters tuned for the BiLSTM, which
  may favour the BiLSTM.

Kept: BiLSTM.

## Final model

The final setting ran 12 times (four experiments × three seeds). The
submitted model is an ensemble of all 12 runs: each run predicts class
probabilities, and the ensemble averages them. No member is trained again and
none is chosen by its validation score.

| | val F1 | run_test F1 |
|---|---|---|
| **submitted: ensemble of the 12 runs** | **0.6116** | **0.6142** |
| ensemble of 3 seeds, mean of the 4 experiments | 0.6048 | 0.6074 |
| single run, mean of 12 | 0.5974 ± 0.0068 | 0.5906 ± 0.0113 |
| single run with the highest val F1 (`p4-full-s2`) | 0.6130 | 0.6136 |
| reference baseline (test split) | | 0.5518 |

- Averaging helps every time: each three-seed ensemble beats the mean of its
  own three runs (4 of 4), and 12 runs beat 3.
- The best single run scores about as high, but it was picked out of 12 by its
  validation score, so part of its score is luck on this split. The ensemble
  involves no such choice, so its validation score is the more honest
  estimate for unseen data.
- An ensemble of BiLSTM, CNN and GRU runs (9 models) was not better (val F1
  0.6031).

The evaluation script gives 0.614235 on validation, on both MPS and CPU. The
file holds 12 BiLSTMs (37 MB) and scores the validation split in about 0.4 s on
a CPU.

## What mattered

| choice | val F1 effect | evidence |
|---|---|---|
| word-level tokenizer instead of BPE | about +0.017 | strong: ranges of 12 and 9 runs overlap by one run |
| word order (BiLSTM instead of bag of embeddings) | about +0.012 | medium: found in two experiments |
| inverse-frequency class weights | about +0.008 | weak: within noise |
| dropout 0.3 instead of 0.5 | about +0.022 | strong: six of six pairs |
| ensemble of 12 runs instead of one run | about +0.014 | medium: 4 of 4 three-seed ensembles beat their runs |
| language token, weight decay, capacity, learning rate 1e-3 vs 3e-3, GRU or CNN | none | |

## Limitations

- Three seeds per setting. Repeating the same setting and seeds moved the
  three-seed mean of run_test F1 by up to 0.023 (0.5816 to 0.6046).
- Per-language F1 rests on 19 to 271 unacceptable sentences per language.
- The tokenizer hypothesis and the Transformer explanation are not tested
  directly.
- Hyperparameters were tuned one group at a time (coordinate search), not
  jointly.
