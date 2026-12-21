# Step 4 Student v2 report (`mmBERT-small`, active-24k, inter-phrase loss, cluster merging)

- Date: 2026-12-20
- Device: `mps` (training wall time 40.9 min for 4 epochs, best epoch 2)
- Training set: 53,738 examples (pilot 12k, active-8k, active-24k, clean PARSEME train, with `en` PARSEME negative weight 0.25)
- Regularization and loss: dropout 0.15, label smoothing 0.03, weight decay 0.02, inter-phrase negative weight 4.0
- Decoder: average and min-linkage cluster merging (`min_cross >= pair_thresh * 0.70`, `mean_cross >= pair_thresh`)
- Post-hoc temperature scaling: `T_tok=0.90`, `T_pair=0.50`
- Vocabulary pruning: 119,908 of 256,000 tokens (`min_freq=1`, val OOV 1.010%)
- Parameters: 88,333,714 pruned (339.5 MB FP32 checkpoint)

## Epoch curve (`val`, default thresholds 0.55 and 0.55)

| Epoch | Time (s) |   Loss |   Tok |  Pair |  Name | Val PARSEME F1 | Val teacher F1 | Val all F1 |
| ----: | -------: | -----: | ----: | ----: | ----: | -------------: | -------------: | ---------: |
|     1 |    606.0 | 0.6441 | 0.294 | 0.306 | 0.178 |           44.2 |           71.2 |       60.0 |
|     2 |    609.5 | 0.4701 | 0.198 | 0.250 | 0.090 |           52.2 |           75.9 |       66.0 |
|     3 |    604.9 | 0.4225 | 0.160 | 0.241 | 0.085 |           47.3 |           77.3 |       64.8 |
|     4 |    605.7 | 0.4023 | 0.144 | 0.238 | 0.083 |           47.6 |           75.7 |       64.0 |

## Frozen test comparison: Student v2 FP32 vs Student v1 FP32 (best F1 operating point)

| Eval set     | Kind              | v1 F1 | v2 F1 | Delta | v2 Exact P | v2 Exact R | v2 Rel P | Cont R | Disc R |
| ------------ | ----------------- | ----: | ----: | ----: | ---------: | ---------: | -------: | -----: | -----: |
| `en`         | PARSEME gold      |  34.2 |  30.3 |  -3.9 |      45.5% |      22.7% |    51.5% |  34.7% |   7.0% |
| `es`         | Teacher consensus |  48.6 |  72.7 | +24.2 |      82.4% |      65.1% |    85.3% |  64.9% |  66.7% |
| `ca`         | Teacher consensus |  71.3 |  71.4 |  +0.2 |      78.9% |      65.2% |    84.2% |  65.9% |  60.0% |
| `fr`         | PARSEME gold      |  56.4 |  57.4 |  +1.0 |      64.5% |      51.7% |    79.1% |  56.9% |  34.4% |
| `de`         | Teacher consensus |  71.6 |  84.2 | +12.6 |      82.1% |      86.5% |    82.1% |  78.9% |  94.4% |
| `it`         | Teacher consensus |  71.7 |  75.6 |  +3.8 |      79.1% |      72.3% |    83.7% |  75.0% |  57.1% |
| `pt`         | PARSEME gold      |  33.3 |  28.6 |  -4.8 |      25.0% |      33.3% |    25.0% |  33.3% |   0.0% |
| `nl`         | PARSEME gold      |  36.1 |  44.1 |  +8.0 |      65.0% |      33.3% |    80.0% |  35.0% |  31.6% |
| `pl`         | Teacher consensus |  71.6 |  80.8 |  +9.2 |      82.4% |      79.2% |    90.2% |  79.2% |  80.0% |
| `sv`         | PARSEME gold      |  66.3 |  63.1 |  -3.3 |      59.8% |      66.7% |    71.8% |  73.8% |  44.0% |
| `ru`         | Teacher consensus |  67.5 |  77.4 |  +9.9 |      73.5% |      81.8% |    75.5% |  82.1% |  80.0% |
| `uk`         | Teacher consensus |  84.4 |  88.2 |  +3.9 |      88.2% |      88.2% |    88.2% |  89.3% |  83.3% |
| `pt_teacher` | Teacher consensus |  62.9 |  62.0 |  -0.9 |      68.8% |      56.4% |    78.1% |  59.5% |   0.0% |
| `en_teacher` | Teacher consensus |  61.5 |  78.5 | +16.9 |      81.6% |      75.6% |    86.8% |  71.9% |  88.9% |
| `nl_teacher` | Teacher consensus |   n/a |  73.2 |   n/a |      83.3% |      65.2% |    94.4% |  62.5% |  71.4% |

## Frozen test results: high-precision operating point (>=95% val relaxed P)

| Eval set     | Kind              | Thresholds (tok, pair) | Pred of gold | Exact P | Exact R | Exact F1 | Relaxed P | Cont R | Disc R |
| ------------ | ----------------- | ---------------------- | -----------: | ------: | ------: | -------: | --------: | -----: | -----: |
| `en`         | PARSEME gold      | (0.985, 0.920)         |    66 of 132 |   45.5% |   22.7% |     30.3 |     51.5% |  34.7% |   7.0% |
| `es`         | Teacher consensus | (0.985, 0.350)         |     11 of 43 |   81.8% |   20.9% |     33.3 |     81.8% |  16.2% |  50.0% |
| `ca`         | Teacher consensus | (0.992, 0.840)         |      7 of 46 |  100.0% |   15.2% |     26.4 |    100.0% |  12.2% |  40.0% |
| `fr`         | PARSEME gold      | (0.985, 0.450)         |    57 of 263 |   87.7% |   19.0% |     31.2 |     98.2% |  22.8% |   6.6% |
| `de`         | Teacher consensus | (0.985, 0.350)         |     19 of 37 |  100.0% |   51.4% |     67.9 |    100.0% |  42.1% |  61.1% |
| `it`         | Teacher consensus | (0.970, 0.350)         |     33 of 47 |   87.9% |   61.7% |     72.5 |     93.9% |  62.5% |  57.1% |
| `pt`         | PARSEME gold      | (0.720, 0.350)         |       4 of 3 |   25.0% |   33.3% |     28.6 |     25.0% |  33.3% |   0.0% |
| `nl`         | PARSEME gold      | (0.985, 0.350)         |      8 of 39 |  100.0% |   20.5% |     34.0 |    100.0% |   5.0% |  36.8% |
| `pl`         | Teacher consensus | (0.992, 0.350)         |     21 of 53 |   85.7% |   34.0% |     48.6 |    100.0% |  33.3% |  40.0% |
| `sv`         | PARSEME gold      | (0.985, 0.350)         |    22 of 105 |   81.8% |   17.1% |     28.3 |    100.0% |  18.8% |  12.0% |
| `ru`         | Teacher consensus | (0.985, 0.650)         |     24 of 44 |   95.8% |   52.3% |     67.6 |     95.8% |  53.8% |  40.0% |
| `uk`         | Teacher consensus | (0.985, 0.985)         |     22 of 34 |   90.9% |   58.8% |     71.4 |    100.0% |  60.7% |  50.0% |
| `pt_teacher` | Teacher consensus | (0.970, 0.985)         |     21 of 39 |   81.0% |   43.6% |     56.7 |     90.5% |  45.9% |   0.0% |
| `en_teacher` | Teacher consensus | (0.950, 0.350)         |     25 of 41 |   92.0% |   56.1% |     69.7 |     92.0% |  46.9% |  88.9% |
| `nl_teacher` | Teacher consensus | (0.950, 0.950)         |     18 of 23 |   83.3% |   65.2% |     73.2 |     94.4% |  62.5% |  71.4% |

## Real INT8 LiteRT export and direct INT8 calibration (`SEQ_LEN=80`)

- Exported INT8 file: `ml/mwe/checkpoints/v2/mwe_student_v2_int8.tflite` (88.46 MB, down from 338.71 MB FP32 LiteRT)
- Fixed input shape: `[1, 80]`, `MAX_WORDS=48`
- CPU latency (8 threads, 2467 test sentences): p50 25.7 ms, p95 28.4 ms
- CPU latency (1 thread, 150 test sentences): p50 27.3 ms, p95 27.6 ms
- Direct INT8 temperatures: `T_tok=0.90`, `T_pair=0.50`

| Eval set     | Kind              | v1 INT8 F1 | v2 FP32 F1 | v2 INT8 F1 | v1 INT8 HP RelP | v2 FP32 HP RelP | v2 INT8 HP RelP | v2 INT8 HP pred of gold |
| ------------ | ----------------- | ---------: | ---------: | ---------: | --------------: | --------------: | --------------: | ----------------------: |
| `es`         | Teacher consensus |       55.1 |       72.0 |       68.4 |           91.7% |           81.8% |          100.0% |                 4 of 42 |
| `ca`         | Teacher consensus |       69.8 |       73.2 |       73.3 |           87.5% |          100.0% |          100.0% |                 7 of 44 |
| `de`         | Teacher consensus |       73.5 |       84.2 |       80.0 |           91.3% |          100.0% |          100.0% |                17 of 37 |
| `nl`         | PARSEME gold      |       31.6 |       44.1 |       49.2 |           70.0% |          100.0% |          100.0% |                 8 of 39 |
| `pl`         | Teacher consensus |       74.1 |       80.8 |       81.9 |           95.1% |          100.0% |          100.0% |                21 of 53 |
| `sv`         | PARSEME gold      |       64.4 |       61.7 |       61.7 |           97.1% |          100.0% |          100.0% |               22 of 101 |
| `ru`         | Teacher consensus |       66.7 |       77.4 |       76.8 |           92.9% |           95.8% |          100.0% |                15 of 44 |
| `uk`         | Teacher consensus |       81.8 |       88.2 |       83.8 |           95.7% |          100.0% |          100.0% |                19 of 34 |
| `fr`         | PARSEME gold      |       59.5 |       58.1 |       58.7 |           95.5% |           98.0% |           98.0% |               49 of 203 |
| `pt_teacher` | Teacher consensus |       60.9 |       62.0 |       64.0 |           94.1% |           90.5% |           95.2% |                21 of 39 |
| `nl_teacher` | Teacher consensus |        n/a |       73.2 |       75.6 |             n/a |           94.4% |           93.8% |                16 of 23 |
| `en_teacher` | Teacher consensus |       65.8 |       78.5 |       79.5 |           94.1% |           92.0% |           92.9% |                28 of 41 |
| `it`         | Teacher consensus |       67.4 |       75.6 |       74.2 |           92.3% |           93.9% |           90.9% |                33 of 47 |
| `en`         | PARSEME gold      |       36.1 |       30.3 |       32.8 |           48.5% |           52.5% |           56.2% |               16 of 119 |
| `pt`         | PARSEME gold      |       33.3 |       28.6 |       28.6 |           50.0% |           25.0% |           25.0% |                  4 of 3 |

## Direct INT8 calibrated thresholds (`thresholds-v2-int8.json`)

| Eval set     | F1 thresholds (tok, pair) | HP thresholds (tok, pair) |
| ------------ | ------------------------- | ------------------------- |
| `es`         | (0.880, 0.350)            | (0.992, 0.350)            |
| `ca`         | (0.840, 0.550)            | (0.992, 0.350)            |
| `de`         | (0.650, 0.350)            | (0.985, 0.350)            |
| `nl`         | (0.350, 0.950)            | (0.985, 0.350)            |
| `pl`         | (0.840, 0.350)            | (0.992, 0.350)            |
| `sv`         | (0.720, 0.350)            | (0.985, 0.350)            |
| `ru`         | (0.350, 0.450)            | (0.992, 0.350)            |
| `uk`         | (0.720, 0.350)            | (0.985, 0.992)            |
| `fr`         | (0.550, 0.350)            | (0.985, 0.350)            |
| `pt_teacher` | (0.350, 0.780)            | (0.970, 0.970)            |
| `nl_teacher` | (0.840, 0.950)            | (0.950, 0.950)            |
| `en_teacher` | (0.720, 0.350)            | (0.920, 0.350)            |
| `it`         | (0.920, 0.350)            | (0.970, 0.350)            |
| `en`         | (0.970, 0.880)            | (0.992, 0.992)            |
| `pt`         | (0.720, 0.350)            | (0.720, 0.350)            |
