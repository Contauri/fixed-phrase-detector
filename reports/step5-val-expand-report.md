# Step 5 validation expansion pre-labelling report

- Date: 2026-12-20
- Mode: `full3` (`enforce_distillable_text: true`, `temperature: 0`, `default_b1`)
- Output: `ml/mwe/data/eval/val_expand_v3_labelled.jsonl`
- Sentences labelled: 900
- Elapsed time: 4.9 min (296.8 s)
- DeepSeek trigger rate: 100.0% (900 of 900)
- Phrase counts: 388 unanimous (3 of 3), 216 majority (2 of 3), 315 single-vote (1 of 3, masked in training loss)
- Live API spend: $0.4561
- Total value including cache hits: $0.4561 (projected 12,000 sentences: $6.08)

## Per-language summary

| Lang | Sentences | DeepSeek rate | 3 of 3 | 2 of 3 | 1 of 3 | Non-name (>=2) | Names (>=2) | Parse err | Align fail |
| ---- | --------: | ------------: | -----: | -----: | -----: | -------------: | ----------: | --------: | ---------: |
| `en` |       150 |        100.0% |     47 |     22 |     51 |             35 |          34 |         0 |          5 |
| `es` |       150 |        100.0% |     90 |     53 |     55 |             70 |          73 |         0 |         10 |
| `ca` |       150 |        100.0% |     78 |     41 |     58 |             69 |          50 |         0 |          6 |
| `it` |       150 |        100.0% |     48 |     35 |     73 |             46 |          37 |         0 |          9 |
| `pt` |       150 |        100.0% |     88 |     43 |     43 |             68 |          63 |         0 |          7 |
| `nl` |       150 |        100.0% |     37 |     22 |     35 |             31 |          28 |         0 |          6 |

## Per-model API usage

| Model                 | Live calls | Cache hits | Retries | Live spend | Total cost | Avg reason tok | Parse err | Align fail |
| --------------------- | ---------: | ---------: | ------: | ---------: | ---------: | -------------: | --------: | ---------: |
| `qwen4-35b-a3b`       |        900 |          0 |       0 |    $0.1395 |    $0.1395 |            338 |         0 |         19 |
| `mistral-5-nano`      |        900 |          0 |       0 |    $0.1284 |    $0.1284 |            692 |         0 |         15 |
| `deepseek-v4.1-flash` |        900 |          0 |       1 |    $0.1882 |    $0.1882 |            627 |         0 |          9 |
