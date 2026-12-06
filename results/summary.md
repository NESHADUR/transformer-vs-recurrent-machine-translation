# Test-set results

BLEU is sacrebleu corpus BLEU on detokenised, lower-cased text. With one seed per configuration the brackets are 95% percentile bootstrap confidence intervals; with several seeds they are mean ± standard deviation across seeds.

## English→German (en-de)

| Model | Params | BLEU | chrF | chrF++ | TER↓ | METEOR | ROUGE-L | best ep. |
|---|---|---|---|---|---|---|---|---|
| Transformer | 9,490,861 | 34.58 [32.85, 36.16] | 57.67 | 56.37 | 46.34 | 0.61 | 0.62 | 15 |
| LSTM–GRU | 21,327,277 | 28.18 [26.56, 29.77] | 50.95 | 49.82 | 52.71 | 0.55 | 0.56 | 8 |
| RNN–GRU | 18,568,621 | 29.04 [27.29, 30.35] | 51.60 | 50.46 | 52.61 | 0.56 | 0.56 | 15 |

## English→French (en-fr)

| Model | Params | BLEU | chrF | chrF++ | TER↓ | METEOR | ROUGE-L | best ep. |
|---|---|---|---|---|---|---|---|---|
| Transformer | 8,781,382 | 33.47 [32.06, 34.89] | 55.67 | 54.59 | 47.45 | 0.60 | 0.61 | 13 |
| LSTM–GRU | 19,201,606 | 27.78 [26.44, 28.92] | 49.03 | 48.29 | 53.16 | 0.53 | 0.55 | 9 |
| RNN–GRU | 16,442,950 | 28.52 [27.18, 29.80] | 50.12 | 49.29 | 53.53 | 0.54 | 0.55 | 23 |

## English→Czech (en-cs)

| Model | Params | BLEU | chrF | chrF++ | TER↓ | METEOR | ROUGE-L | best ep. |
|---|---|---|---|---|---|---|---|---|
| Transformer | 10,782,082 | 19.40 [18.03, 20.72] | 39.72 | 38.93 | 66.50 | 0.43 | 0.50 | 9 |
| LSTM–GRU | 25,195,906 | 16.85 [15.54, 18.04] | 34.64 | 34.33 | 64.14 | 0.39 | 0.45 | 9 |
| RNN–GRU | 22,437,250 | 16.52 [15.27, 17.68] | 35.01 | 34.54 | 65.09 | 0.39 | 0.45 | 12 |

