# Step 2A pilot teacher labelling report

- Date: 2026-12-20
- Mode: `cascade-pos` (`enforce_distillable_text: true`, `temperature: 0`, `default_b1`)
- Output: `ml/mwe/data/pilot/pilot-12k-labelled.jsonl`
- Sentences labelled: 12000
- Elapsed time: 0.3 min (17.1 s)
- DeepSeek trigger rate: 52.9% (6354 of 12000)
- Phrase counts: 5835 unanimous (3 of 3), 2931 majority (2 of 3), 3091 single-vote (1 of 3, masked in training loss)
- Live API spend: $0.0088
- Total value including cache hits: $5.4098 (projected 12,000 sentences: $5.41)

## Per-language summary

| Lang | Sentences | DeepSeek rate | 3 of 3 | 2 of 3 | 1 of 3 | Non-name (>=2) | Names (>=2) | Parse err | Align fail |
| ---- | --------: | ------------: | -----: | -----: | -----: | -------------: | ----------: | --------: | ---------: |
| `en` |      1000 |         49.6% |    473 |    205 |    186 |            388 |         290 |         0 |         31 |
| `es` |      1000 |         62.8% |    628 |    316 |    374 |            513 |         431 |         0 |         14 |
| `ca` |      1000 |         62.3% |    602 |    343 |    409 |            510 |         435 |         0 |         22 |
| `fr` |      1000 |         59.3% |    530 |    307 |    348 |            539 |         298 |         0 |         44 |
| `de` |      1000 |         45.5% |    415 |    202 |    190 |            315 |         302 |         0 |         25 |
| `it` |      1000 |         48.3% |    416 |    252 |    295 |            391 |         277 |         0 |         17 |
| `pt` |      1000 |         58.0% |    602 |    254 |    286 |            430 |         426 |         0 |         38 |
| `nl` |      1000 |         45.0% |    377 |    172 |    173 |            322 |         227 |         0 |         26 |
| `pl` |      1000 |         66.8% |    601 |    266 |    224 |            532 |         335 |         0 |         21 |
| `sv` |      1000 |         42.0% |    353 |    161 |    159 |            330 |         184 |         0 |         14 |
| `ru` |      1000 |         47.7% |    421 |    208 |    215 |            397 |         232 |         0 |         25 |
| `uk` |      1000 |         48.1% |    417 |    245 |    232 |            373 |         289 |         0 |         19 |

## Per-model API usage

| Model                 | Live calls | Cache hits | Retries | Live spend | Total cost | Avg reason tok | Parse err | Align fail |
| --------------------- | ---------: | ---------: | ------: | ---------: | ---------: | -------------: | --------: | ---------: |
| `qwen4-35b-a3b`       |          0 |      12000 |       0 |    $0.0000 |    $2.0118 |            365 |         0 |        134 |
| `mistral-5-nano`      |          0 |      12000 |       0 |    $0.0000 |    $1.6915 |            748 |         0 |        106 |
| `deepseek-v4.1-flash` |         18 |       6336 |       0 |    $0.0088 |    $1.7066 |            869 |         0 |         56 |
