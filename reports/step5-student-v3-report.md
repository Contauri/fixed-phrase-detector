# Step 5 Student v3 report (`mmBERT-small`, active-10.5k, expanded val calibration)

- Date: 2026-12-20
- Device: `mps` (training wall time 48.9 min for 4 epochs, best epoch 4)
- Training set: 64,238 examples (pilot 12k, active-8k, active-24k, active-10.5k, clean PARSEME train, with `en` PARSEME negative weight 0.25)
- Validation calibration: expanded to 250 sentences for `es`, `ca`, `it`, `pt_teacher`, `nl_teacher`, and `en_teacher` with finer threshold grid through `0.996`
- Regularization and loss: dropout 0.15, label smoothing 0.03, weight decay 0.02, inter-phrase negative weight 4.0
- Decoder: average and min-linkage cluster merging (`min_cross >= pair_thresh * 0.70`, `mean_cross >= pair_thresh`)
- Post-hoc temperature scaling: `T_tok=1.00`, `T_pair=0.50`
- Vocabulary pruning: 119,945 of 256,000 tokens (`min_freq=1`, val OOV 0.740%)
- Parameters: 88,347,922 pruned (339.5 MB FP32 checkpoint)

## Epoch curve (`val`, default thresholds 0.55 and 0.55)

| Epoch | Time (s) |   Loss |   Tok |  Pair |  Name | Val PARSEME F1 | Val teacher F1 | Val all F1 |
| ----: | -------: | -----: | ----: | ----: | ----: | -------------: | -------------: | ---------: |
|     1 |    731.0 | 0.5953 | 0.278 | 0.283 | 0.135 |           47.1 |           71.7 |       61.5 |
|     2 |    722.5 | 0.4640 | 0.200 | 0.242 | 0.090 |           52.6 |           75.8 |       66.1 |
|     3 |    723.0 | 0.4188 | 0.162 | 0.236 | 0.085 |           50.7 |           78.5 |       66.9 |
|     4 |    723.8 | 0.3985 | 0.145 | 0.233 | 0.083 |           52.8 |           77.1 |       67.0 |

## Frozen test comparison: Student v3 FP32 vs Student v2 FP32 (best F1 operating point)

| Eval set     | Kind              | v2 F1 | v3 F1 | Delta | v3 Exact P | v3 Exact R | v3 Rel P | Cont R | Disc R |
| ------------ | ----------------- | ----: | ----: | ----: | ---------: | ---------: | -------: | -----: | -----: |
| `en`         | PARSEME gold      |  30.3 |  33.0 |  +2.7 |      30.2% |      36.4% |    33.3% |  56.0% |  10.5% |
| `es`         | Teacher consensus |  72.7 |  61.4 | -11.4 |      60.0% |      62.8% |    71.1% |  64.9% |  50.0% |
| `ca`         | Teacher consensus |  71.4 |  66.7 |  -4.8 |      68.2% |      65.2% |    75.0% |  65.9% |  60.0% |
| `fr`         | PARSEME gold      |  57.4 |  61.9 |  +4.6 |      74.1% |      53.2% |    84.1% |  55.9% |  44.3% |
| `de`         | Teacher consensus |  84.2 |  86.1 |  +1.9 |      88.6% |      83.8% |    88.6% |  73.7% |  94.4% |
| `it`         | Teacher consensus |  75.6 |  71.2 |  -4.4 |      64.9% |      78.7% |    70.2% |  82.5% |  57.1% |
| `pt`         | PARSEME gold      |  28.6 |  28.6 |  +0.0 |      25.0% |      33.3% |    25.0% |  33.3% |   0.0% |
| `nl`         | PARSEME gold      |  44.1 |  47.5 |  +3.4 |      70.0% |      35.9% |    80.0% |  30.0% |  42.1% |
| `pl`         | Teacher consensus |  80.8 |  84.6 |  +3.8 |      86.3% |      83.0% |    94.1% |  83.3% |  80.0% |
| `sv`         | PARSEME gold      |  63.1 |  70.7 |  +7.6 |      69.1% |      72.4% |    76.4% |  78.8% |  52.0% |
| `ru`         | Teacher consensus |  77.4 |  81.0 |  +3.5 |      85.0% |      77.3% |    90.0% |  79.5% |  60.0% |
| `uk`         | Teacher consensus |  88.2 |  80.6 |  -7.6 |      81.8% |      79.4% |    90.9% |  82.1% |  66.7% |
| `pt_teacher` | Teacher consensus |  62.0 |  68.5 |  +6.5 |      73.5% |      64.1% |    82.4% |  67.6% |   0.0% |
| `en_teacher` | Teacher consensus |  78.5 |  80.0 |  +1.5 |      82.1% |      78.0% |    84.6% |  75.0% |  88.9% |
| `nl_teacher` | Teacher consensus |  73.2 |  74.4 |  +1.2 |      80.0% |      69.6% |    90.0% |  62.5% |  85.7% |

## Frozen test results: high-precision operating point (>=95% val relaxed P)

| Eval set     | Kind              | Thresholds (tok, pair) | Pred of gold | Exact P | Exact R | Exact F1 | Relaxed P | Cont R | Disc R |
| ------------ | ----------------- | ---------------------- | -----------: | ------: | ------: | -------: | --------: | -----: | -----: |
| `en`         | PARSEME gold      | (0.992, 0.960)         |    20 of 132 |   25.0% |    3.8% |      6.6 |     30.0% |   6.7% |   0.0% |
| `es`         | Teacher consensus | (0.994, 0.350)         |      5 of 43 |   80.0% |    9.3% |     16.7 |    100.0% |   8.1% |  16.7% |
| `ca`         | Teacher consensus | (0.996, 0.350)         |      0 of 46 |    0.0% |    0.0% |      0.0 |      0.0% |   0.0% |   0.0% |
| `fr`         | PARSEME gold      | (0.980, 0.350)         |   153 of 263 |   80.4% |   46.8% |     59.1 |     89.5% |  48.5% |  41.0% |
| `de`         | Teacher consensus | (0.994, 0.350)         |     14 of 37 |   92.9% |   35.1% |     51.0 |     92.9% |  21.1% |  50.0% |
| `it`         | Teacher consensus | (0.990, 0.980)         |     26 of 47 |   84.6% |   46.8% |     60.3 |     88.5% |  52.5% |  14.3% |
| `pt`         | PARSEME gold      | (0.350, 0.550)         |       4 of 3 |   25.0% |   33.3% |     28.6 |     25.0% |  33.3% |   0.0% |
| `nl`         | PARSEME gold      | (0.994, 0.350)         |      4 of 39 |   75.0% |    7.7% |     14.0 |    100.0% |   5.0% |  10.5% |
| `pl`         | Teacher consensus | (0.996, 0.350)         |      8 of 53 |  100.0% |   15.1% |     26.2 |    100.0% |  14.6% |  20.0% |
| `sv`         | PARSEME gold      | (0.988, 0.350)         |    39 of 105 |   79.5% |   29.5% |     43.1 |     89.7% |  33.8% |  16.0% |
| `ru`         | Teacher consensus | (0.992, 0.350)         |     22 of 44 |   95.5% |   47.7% |     63.6 |     95.5% |  48.7% |  40.0% |
| `uk`         | Teacher consensus | (0.990, 0.880)         |     22 of 34 |   90.9% |   58.8% |     71.4 |    100.0% |  57.1% |  66.7% |
| `pt_teacher` | Teacher consensus | (0.992, 0.350)         |     14 of 39 |   92.9% |   33.3% |     49.1 |    100.0% |  35.1% |   0.0% |
| `en_teacher` | Teacher consensus | (0.988, 0.350)         |     12 of 41 |   91.7% |   26.8% |     41.5 |    100.0% |  18.8% |  55.6% |
| `nl_teacher` | Teacher consensus | (0.994, 0.350)         |      5 of 23 |   80.0% |   17.4% |     28.6 |    100.0% |  12.5% |  28.6% |

## Real INT8 LiteRT export and direct INT8 calibration (`SEQ_LEN=80`)

- Exported INT8 file: `ml/mwe/checkpoints/v3/mwe_student_v3_int8.tflite` (88.48 MB, down from 338.76 MB FP32 LiteRT)
- Fixed input shape: `[1, 80]`, `MAX_WORDS=48`
- CPU latency (8 threads, 2467 test sentences): p50 25.8 ms, p95 28.9 ms
- CPU latency (1 thread, 150 test sentences): p50 27.3 ms, p95 27.4 ms
- Direct INT8 temperatures: `T_tok=1.00`, `T_pair=0.50`

| Eval set     | Kind              | v2 INT8 F1 | v3 FP32 F1 | v3 INT8 F1 | v2 INT8 HP RelP | v3 FP32 HP RelP | v3 INT8 HP RelP | v2 HP pred | v3 HP pred |
| ------------ | ----------------- | ---------: | ---------: | ---------: | --------------: | --------------: | --------------: | ---------: | ---------: |
| `ca`         | Teacher consensus |       73.3 |       68.2 |       68.2 |          100.0% |            0.0% |          100.0% |    7 of 44 |    1 of 44 |
| `pl`         | Teacher consensus |       81.9 |       84.6 |       85.4 |          100.0% |          100.0% |          100.0% |   21 of 53 |   26 of 53 |
| `uk`         | Teacher consensus |       83.8 |       80.6 |       77.6 |          100.0% |          100.0% |          100.0% |   19 of 34 |   22 of 34 |
| `pt_teacher` | Teacher consensus |       64.0 |       68.5 |       70.1 |           95.2% |          100.0% |          100.0% |   21 of 39 |   14 of 39 |
| `nl_teacher` | Teacher consensus |       75.6 |       74.4 |       74.4 |           93.8% |          100.0% |          100.0% |   16 of 23 |    5 of 23 |
| `ru`         | Teacher consensus |       76.8 |       81.0 |       82.5 |          100.0% |           95.5% |           93.3% |   15 of 44 |   15 of 44 |
| `fr`         | PARSEME gold      |       58.7 |       62.1 |       60.7 |           98.0% |           89.2% |           92.5% |  49 of 203 | 106 of 203 |
| `sv`         | PARSEME gold      |       61.7 |       69.6 |       67.0 |          100.0% |           89.5% |           89.7% |  22 of 101 |  39 of 101 |
| `en_teacher` | Teacher consensus |       79.5 |       80.0 |       81.5 |           92.9% |          100.0% |           88.9% |   28 of 41 |    9 of 41 |
| `de`         | Teacher consensus |       80.0 |       86.1 |       86.1 |          100.0% |           92.9% |           88.0% |   17 of 37 |   25 of 37 |
| `nl`         | PARSEME gold      |       49.2 |       47.5 |       47.5 |          100.0% |          100.0% |           86.7% |    8 of 39 |   15 of 39 |
| `it`         | Teacher consensus |       74.2 |       71.2 |       71.8 |           90.9% |           88.5% |           86.5% |   33 of 47 |   37 of 47 |
| `pt`         | PARSEME gold      |       28.6 |       28.6 |       28.6 |           25.0% |           25.0% |           25.0% |     4 of 3 |     4 of 3 |
| `en`         | PARSEME gold      |       32.8 |       33.3 |       35.4 |           56.2% |           29.4% |           23.5% |  16 of 119 |  17 of 119 |
| `es`         | Teacher consensus |       68.4 |       60.5 |       59.1 |          100.0% |          100.0% |            0.0% |    4 of 42 |    0 of 42 |

## Direct INT8 calibrated thresholds (`thresholds-v3-int8.json`)

| Eval set     | F1 thresholds (tok, pair) | HP thresholds (tok, pair) |
| ------------ | ------------------------- | ------------------------- |
| `ca`         | (0.950, 0.350)            | (0.996, 0.350)            |
| `pl`         | (0.550, 0.350)            | (0.994, 0.350)            |
| `uk`         | (0.910, 0.880)            | (0.990, 0.880)            |
| `pt_teacher` | (0.780, 0.650)            | (0.992, 0.350)            |
| `nl_teacher` | (0.975, 0.350)            | (0.994, 0.350)            |
| `ru`         | (0.910, 0.880)            | (0.994, 0.350)            |
| `fr`         | (0.350, 0.350)            | (0.985, 0.720)            |
| `sv`         | (0.910, 0.880)            | (0.988, 0.350)            |
| `en_teacher` | (0.880, 0.910)            | (0.990, 0.992)            |
| `de`         | (0.350, 0.350)            | (0.985, 0.350)            |
| `nl`         | (0.350, 0.985)            | (0.990, 0.350)            |
| `it`         | (0.350, 0.550)            | (0.975, 0.988)            |
| `pt`         | (0.350, 0.450)            | (0.950, 0.350)            |
| `en`         | (0.980, 0.996)            | (0.992, 0.975)            |
| `es`         | (0.720, 0.350)            | (0.996, 0.350)            |
