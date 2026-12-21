# Step 5 active-10.5k teacher labelling report

- Date: 2026-12-20
- Mode: `cascade-strict` (`enforce_distillable_text: true`, `temperature: 0`, `default_b1`)
- Output: `ml/mwe/data/active/active-10.5k-labelled.jsonl`
- Sentences labelled: 10500
- Elapsed time: 14.5 min (870.4 s)
- DeepSeek trigger rate: 37.7% (3957 of 10500)
- Phrase counts: 2305 unanimous (3 of 3), 9071 majority (2 of 3), 3532 single-vote (1 of 3, masked in training loss)
- Live API spend: $0.2327
- Total value including cache hits: $5.9432 (projected 12,000 sentences: $6.79)

## Per-language summary

| Lang | Sentences | DeepSeek rate | 3 of 3 | 2 of 3 | 1 of 3 | Non-name (>=2) | Names (>=2) | Parse err | Align fail |
| ---- | --------: | ------------: | -----: | -----: | -----: | -------------: | ----------: | --------: | ---------: |
| `en` |       900 |         27.7% |    131 |    714 |    168 |            619 |         226 |         0 |          6 |
| `es` |      2500 |         40.6% |    654 |   2347 |    942 |           1930 |        1071 |         0 |         62 |
| `ca` |      1500 |         43.1% |    429 |   1434 |    605 |           1250 |         613 |         0 |         56 |
| `fr` |       400 |         39.0% |     89 |    354 |    153 |            327 |         116 |         0 |         15 |
| `it` |      1700 |         41.1% |    346 |   1344 |    660 |           1183 |         507 |         0 |         45 |
| `pt` |      2100 |         37.1% |    525 |   1891 |    710 |           1537 |         879 |         0 |         72 |
| `nl` |      1000 |         28.9% |     90 |    668 |    196 |            560 |         198 |         0 |         41 |
| `sv` |       400 |         31.3% |     41 |    319 |     98 |            294 |          66 |         0 |          7 |

## Per-model API usage

| Model                 | Live calls | Cache hits | Retries | Live spend | Total cost | Avg reason tok | Parse err | Align fail |
| --------------------- | ---------: | ---------: | ------: | ---------: | ---------: | -------------: | --------: | ---------: |
| `qwen4-35b-a3b`       |        362 |      10138 |       0 |    $0.0825 |    $2.2070 |            486 |         0 |        161 |
| `mistral-5-nano`      |        369 |      10131 |       0 |    $0.0830 |    $2.0284 |           1110 |         0 |        114 |
| `deepseek-v4.1-flash` |        153 |       3804 |       0 |    $0.0672 |    $1.7078 |           1311 |         0 |         29 |
