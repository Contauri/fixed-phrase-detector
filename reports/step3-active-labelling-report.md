# Step 2A pilot teacher labelling report

- Date: 2026-12-20
- Mode: `cascade-strict` (`enforce_distillable_text: true`, `temperature: 0`, `default_b1`)
- Output: `ml/mwe/data/active/active-8k-labelled.jsonl`
- Sentences labelled: 8000
- Elapsed time: 47.6 min (2854.8 s)
- DeepSeek trigger rate: 41.6% (3330 of 8000)
- Phrase counts: 2257 unanimous (3 of 3), 7686 majority (2 of 3), 2965 single-vote (1 of 3, masked in training loss)
- Live API spend: $4.6820
- Total value including cache hits: $5.0077 (projected 12,000 sentences: $7.51)

## Per-language summary

| Lang | Sentences | DeepSeek rate | 3 of 3 | 2 of 3 | 1 of 3 | Non-name (>=2) | Names (>=2) | Parse err | Align fail |
| ---- | --------: | ------------: | -----: | -----: | -----: | -------------: | ----------: | --------: | ---------: |
| `en` |       650 |         34.2% |    161 |    609 |    147 |            580 |         190 |         0 |         10 |
| `es` |       950 |         46.3% |    365 |    972 |    429 |            908 |         429 |         0 |         26 |
| `ca` |       950 |         48.0% |    365 |    966 |    494 |            932 |         399 |         0 |         36 |
| `fr` |       650 |         41.1% |    188 |    661 |    262 |            604 |         245 |         0 |         40 |
| `de` |       650 |         38.2% |    146 |    623 |    176 |            556 |         213 |         0 |         20 |
| `it` |       950 |         47.4% |    293 |    912 |    447 |            867 |         338 |         0 |         53 |
| `pt` |       650 |         46.6% |    216 |    631 |    273 |            603 |         244 |         1 |         42 |
| `nl` |       950 |         35.9% |    190 |    829 |    303 |            783 |         236 |         0 |         41 |
| `pl` |       400 |         38.0% |     79 |    389 |    100 |            382 |          86 |         0 |         11 |
| `sv` |       400 |         31.8% |     84 |    366 |     71 |            370 |          80 |         0 |          5 |
| `ru` |       400 |         37.5% |     95 |    355 |    135 |            341 |         109 |         0 |          7 |
| `uk` |       400 |         43.5% |     75 |    373 |    128 |            347 |         101 |         0 |         17 |

## Per-model API usage

| Model                 | Live calls | Cache hits | Retries | Live spend | Total cost | Avg reason tok | Parse err | Align fail |
| --------------------- | ---------: | ---------: | ------: | ---------: | ---------: | -------------: | --------: | ---------: |
| `qwen4-35b-a3b`       |       7607 |        393 |       2 |    $1.7523 |    $1.8610 |            548 |         0 |        119 |
| `mistral-5-nano`      |       7616 |        384 |       1 |    $1.6865 |    $1.8016 |           1280 |         1 |        155 |
| `deepseek-v4.1-flash` |       3124 |        206 |       1 |    $1.2432 |    $1.3450 |           1442 |         0 |         34 |
