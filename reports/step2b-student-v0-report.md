# Step 2B Student v0 report (`mmBERT-small` pruned to 12 languages)

- Date: 2026-12-20
- Device: `mps` (training wall time 16.7 min for 4 epochs, best epoch 4)
- Training set: `21738` examples (`pilot-12k-labelled.jsonl` with clitic recovery plus clean PARSEME train)
- Paid API spend for Student v0: $0.00
- Vocabulary pruning: 120,732 of 256,000 tokens (47.2%)
- Parameters: 88,650,130 pruned (original ~140,593,042)
- Footprint: 340.7 MB FP32 checkpoint, estimated ~84.5 MB INT8 weights
- Single-sentence CPU inference latency (100 sentences): p50 18.6 ms, p95 27.1 ms
- Weakest PARSEME gold language (F1 operating point): `en` (33.6 F1)
- Weakest teacher-consensus language (F1 operating point): `es` (46.6 F1)

## Epoch curve (`val`, default thresholds 0.55 and 0.55)

| Epoch | Time (s) |   Loss |   Tok |  Pair |  Name | Val PARSEME F1 | Val teacher F1 | Val all F1 |
| ----: | -------: | -----: | ----: | ----: | ----: | -------------: | -------------: | ---------: |
|     1 |    249.9 | 0.3604 | 0.235 | 0.109 | 0.067 |           40.0 |           59.6 |       51.4 |
|     2 |    239.2 | 0.0973 | 0.079 | 0.014 | 0.017 |           47.0 |           64.7 |       57.3 |
|     3 |    243.9 | 0.0382 | 0.030 | 0.006 | 0.008 |           48.9 |           62.6 |       56.9 |
|     4 |    240.5 | 0.0146 | 0.011 | 0.003 | 0.004 |           50.6 |           65.5 |       59.3 |

## Frozen test results (best F1 operating point calibrated on `val`)

PARSEME languages measure gold accuracy. The other seven languages measure agreement against the 3-teacher ensemble.

| Lang | Eval kind         | Thresholds (tok, pair) | Pred of gold | Exact P | Exact R | Exact F1 | Relaxed P | Cont R | Disc R |
| ---- | ----------------- | ---------------------- | -----------: | ------: | ------: | -------: | --------: | -----: | -----: |
| `en` | PARSEME gold      | (0.35, 0.65)           |   166 of 132 |   30.1% |   37.9% |     33.6 |     36.1% |  58.7% |  10.5% |
| `es` | Teacher consensus | (0.35, 0.90)           |     30 of 43 |   56.7% |   39.5% |     46.6 |     66.7% |  35.1% |  66.7% |
| `ca` | Teacher consensus | (0.35, 0.72)           |     48 of 46 |   54.2% |   56.5% |     55.3 |     64.6% |  56.1% |  60.0% |
| `fr` | PARSEME gold      | (0.35, 0.84)           |   165 of 263 |   75.8% |   47.5% |     58.4 |     90.3% |  49.0% |  42.6% |
| `de` | Teacher consensus | (0.35, 0.94)           |     28 of 37 |   78.6% |   59.5% |     67.7 |     85.7% |  52.6% |  66.7% |
| `it` | Teacher consensus | (0.35, 0.94)           |     40 of 47 |   57.5% |   48.9% |     52.9 |     67.5% |  50.0% |  42.9% |
| `pt` | PARSEME gold      | (0.55, 0.35)           |       2 of 3 |   50.0% |   33.3% |     40.0 |     50.0% |  33.3% |   0.0% |
| `nl` | PARSEME gold      | (0.55, 0.35)           |     22 of 39 |   54.5% |   30.8% |     39.3 |     72.7% |  30.0% |  31.6% |
| `pl` | Teacher consensus | (0.35, 0.94)           |     40 of 53 |   92.5% |   69.8% |     79.6 |     92.5% |  68.8% |  80.0% |
| `sv` | PARSEME gold      | (0.65, 0.45)           |    97 of 105 |   70.1% |   64.8% |     67.3 |     81.4% |  71.2% |  44.0% |
| `ru` | Teacher consensus | (0.78, 0.90)           |     37 of 44 |   78.4% |   65.9% |     71.6 |     83.8% |  71.8% |  20.0% |
| `uk` | Teacher consensus | (0.78, 0.78)           |     28 of 34 |   85.7% |   70.6% |     77.4 |     89.3% |  78.6% |  33.3% |

## Frozen test results (high-precision operating point calibrated on `val`)

| Lang | Eval kind         | Thresholds (tok, pair) | Pred of gold | Exact P | Exact R | Exact F1 | Relaxed P | Cont R | Disc R |
| ---- | ----------------- | ---------------------- | -----------: | ------: | ------: | -------: | --------: | -----: | -----: |
| `en` | PARSEME gold      | (0.94, 0.72)           |   100 of 132 |   42.0% |   31.8% |     36.2 |     47.0% |  49.3% |   8.8% |
| `es` | Teacher consensus | (0.94, 0.94)           |     23 of 43 |   65.2% |   34.9% |     45.5 |     78.3% |  29.7% |  66.7% |
| `ca` | Teacher consensus | (0.90, 0.94)           |     38 of 46 |   63.2% |   52.2% |     57.1 |     71.1% |  48.8% |  80.0% |
| `fr` | PARSEME gold      | (0.35, 0.94)           |   143 of 263 |   77.6% |   42.2% |     54.7 |     91.6% |  45.0% |  32.8% |
| `de` | Teacher consensus | (0.35, 0.94)           |     28 of 37 |   78.6% |   59.5% |     67.7 |     85.7% |  52.6% |  66.7% |
| `it` | Teacher consensus | (0.35, 0.94)           |     40 of 47 |   57.5% |   48.9% |     52.9 |     67.5% |  50.0% |  42.9% |
| `pt` | PARSEME gold      | (0.55, 0.35)           |       2 of 3 |   50.0% |   33.3% |     40.0 |     50.0% |  33.3% |   0.0% |
| `nl` | PARSEME gold      | (0.94, 0.35)           |     18 of 39 |   55.6% |   25.6% |     35.1 |     72.2% |  20.0% |  31.6% |
| `pl` | Teacher consensus | (0.35, 0.94)           |     40 of 53 |   92.5% |   69.8% |     79.6 |     92.5% |  68.8% |  80.0% |
| `sv` | PARSEME gold      | (0.94, 0.45)           |    81 of 105 |   79.0% |   61.0% |     68.8 |     90.1% |  66.2% |  44.0% |
| `ru` | Teacher consensus | (0.94, 0.90)           |     35 of 44 |   82.9% |   65.9% |     73.4 |     88.6% |  71.8% |  20.0% |
| `uk` | Teacher consensus | (0.78, 0.78)           |     28 of 34 |   85.7% |   70.6% |     77.4 |     89.3% |  78.6% |  33.3% |

## LiteRT export note

Check the venv output for whether `litert-torch` installed on Python 3.14. INT8 size above is estimated as 1 byte per pruned parameter until `.tflite` export runs.
