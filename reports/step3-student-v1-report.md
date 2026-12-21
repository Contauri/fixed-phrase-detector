# Step 3 Student v1 report (`mmBERT-small`, active-learned + calibrated)

- Date: 2026-12-20
- Device: `mps` (training wall time 22.9 min for 4 epochs, best epoch 3)
- Training set: 29738 examples (pilot 12k, active-learned 8k, clean PARSEME train; `en` PARSEME negative weight 0.25)
- Regularization: dropout 0.15, label smoothing 0.03, weight decay 0.02
- Post-hoc temperature scaling: `T_tok=0.90`, `T_pair=0.50`
- Vocabulary pruning: 119,852 of 256,000 tokens (`min_freq=1`, val OOV 1.041%)
- Parameters: 88,312,210 pruned (339.4 MB FP32 checkpoint, estimated ~84.2 MB INT8 weights)

## Epoch curve (`val`, default thresholds 0.55 and 0.55)

| Epoch | Time (s) |   Loss |   Tok |  Pair |  Name | Val PARSEME F1 | Val teacher F1 | Val all F1 |
| ----: | -------: | -----: | ----: | ----: | ----: | -------------: | -------------: | ---------: |
|     1 |    343.6 | 0.6815 | 0.314 | 0.322 | 0.180 |           43.1 |           62.7 |       54.5 |
|     2 |    335.5 | 0.4774 | 0.204 | 0.250 | 0.093 |           44.0 |           66.4 |       57.0 |
|     3 |    333.5 | 0.4262 | 0.162 | 0.242 | 0.087 |           45.7 |           67.4 |       58.4 |
|     4 |    334.0 | 0.4053 | 0.146 | 0.239 | 0.084 |           44.5 |           67.3 |       57.8 |

## Frozen test comparison: Student v1 vs Student v0 (best F1 operating point)

| Eval set     | Kind              | v0 F1 | v1 F1 | Delta | v1 Exact P | v1 Exact R | v1 Rel P | Cont R | Disc R |
| ------------ | ----------------- | ----: | ----: | ----: | ---------: | ---------: | -------: | -----: | -----: |
| `en`         | PARSEME gold      |  33.6 |  34.2 |  +0.6 |      32.9% |      35.6% |    35.0% |  53.3% |  12.3% |
| `es`         | Teacher consensus |  46.6 |  48.6 |  +2.0 |      63.0% |      39.5% |    77.8% |  37.8% |  50.0% |
| `ca`         | Teacher consensus |  55.3 |  71.3 | +15.9 |      75.6% |      67.4% |    80.5% |  68.3% |  60.0% |
| `fr`         | PARSEME gold      |  58.4 |  56.4 |  -2.0 |      77.0% |      44.5% |    89.5% |  42.6% |  50.8% |
| `de`         | Teacher consensus |  67.7 |  71.6 |  +3.9 |      80.0% |      64.9% |    90.0% |  47.4% |  83.3% |
| `it`         | Teacher consensus |  52.9 |  71.7 | +18.9 |      73.3% |      70.2% |    82.2% |  72.5% |  57.1% |
| `pt`         | PARSEME gold      |  40.0 |  33.3 |  -6.7 |      33.3% |      33.3% |    33.3% |  33.3% |   0.0% |
| `nl`         | PARSEME gold      |  39.3 |  36.1 |  -3.3 |      50.0% |      28.2% |    72.7% |  25.0% |  31.6% |
| `pl`         | Teacher consensus |  79.6 |  71.6 |  -8.0 |      69.6% |      73.6% |    80.4% |  70.8% | 100.0% |
| `sv`         | PARSEME gold      |  67.3 |  66.3 |  -1.0 |      74.1% |      60.0% |    83.5% |  68.8% |  32.0% |
| `ru`         | Teacher consensus |  71.6 |  67.5 |  -4.1 |      75.0% |      61.4% |    86.1% |  66.7% |  20.0% |
| `uk`         | Teacher consensus |  77.4 |  84.4 |  +7.0 |      90.0% |      79.4% |    93.3% |  78.6% |  83.3% |
| `pt_teacher` | Teacher consensus |   n/a |  62.9 |   n/a |      71.0% |      56.4% |    77.4% |  59.5% |   0.0% |
| `en_teacher` | Teacher consensus |   n/a |  61.5 |   n/a |      64.9% |      58.5% |    83.8% |  53.1% |  77.8% |

## Frozen test results: high-precision operating point (>=95% val relaxed P)

| Eval set     | Kind              | Thresholds (tok, pair) | Pred of gold | Exact P | Exact R | Exact F1 | Relaxed P | Cont R | Disc R |
| ------------ | ----------------- | ---------------------- | -----------: | ------: | ------: | -------: | --------: | -----: | -----: |
| `en`         | PARSEME gold      | (0.992, 0.840)         |    40 of 132 |   40.0% |   12.1% |     18.6 |     45.0% |  17.3% |   5.3% |
| `es`         | Teacher consensus | (0.992, 0.985)         |     12 of 43 |   83.3% |   23.3% |     36.4 |     91.7% |  21.6% |  33.3% |
| `ca`         | Teacher consensus | (0.992, 0.985)         |     24 of 46 |   79.2% |   41.3% |     54.3 |     91.7% |  41.5% |  40.0% |
| `fr`         | PARSEME gold      | (0.992, 0.780)         |   104 of 263 |   79.8% |   31.6% |     45.2 |     96.2% |  33.7% |  24.6% |
| `de`         | Teacher consensus | (0.350, 0.985)         |     25 of 37 |   84.0% |   56.8% |     67.7 |     88.0% |  42.1% |  72.2% |
| `it`         | Teacher consensus | (0.992, 0.350)         |     26 of 47 |   80.8% |   44.7% |     57.5 |     92.3% |  45.0% |  42.9% |
| `pt`         | PARSEME gold      | (0.992, 0.350)         |       2 of 3 |   50.0% |   33.3% |     40.0 |     50.0% |  33.3% |   0.0% |
| `nl`         | PARSEME gold      | (0.992, 0.992)         |     10 of 39 |   50.0% |   12.8% |     20.4 |     70.0% |   5.0% |  21.1% |
| `pl`         | Teacher consensus | (0.350, 0.992)         |     42 of 53 |   78.6% |   62.3% |     69.5 |     92.9% |  60.4% |  80.0% |
| `sv`         | PARSEME gold      | (0.992, 0.920)         |    37 of 105 |   78.4% |   27.6% |     40.8 |     97.3% |  33.8% |   8.0% |
| `ru`         | Teacher consensus | (0.985, 0.992)         |     29 of 44 |   79.3% |   52.3% |     63.0 |     93.1% |  56.4% |  20.0% |
| `uk`         | Teacher consensus | (0.992, 0.950)         |     25 of 34 |   92.0% |   67.6% |     78.0 |     96.0% |  64.3% |  83.3% |
| `pt_teacher` | Teacher consensus | (0.992, 0.780)         |     17 of 39 |   82.4% |   35.9% |     50.0 |     94.1% |  37.8% |   0.0% |
| `en_teacher` | Teacher consensus | (0.985, 0.350)         |     17 of 41 |   76.5% |   31.7% |     44.8 |     94.1% |  18.8% |  77.8% |

## Real INT8 LiteRT export and parity

- Exported file: `ml/mwe/checkpoints/v1/mwe_student_v1_int8.tflite` (88.50 MB; FP32 LiteRT 338.69 MB)
- CPU latency (150 test sentences, fixed shape `[1, 128]`): p50 47.1 ms, p95 47.9 ms

| Lang | Sentences | FP32 ExF1 | INT8 ExF1 | FP32 ExP | INT8 ExP | FP32 RelP | INT8 RelP |
| ---- | --------: | --------: | --------: | -------: | -------: | --------: | --------: |
| `nl` |        50 |      36.1 |      31.6 |    50.0% |    50.0% |     72.7% |     72.2% |
| `uk` |       100 |      84.4 |      81.8 |    90.0% |    84.4% |     93.3% |     87.5% |
