# Step 4 active-24k teacher labelling report

- Date: 2026-12-20
- Mode: `cascade-strict` (`enforce_distillable_text: true`, `temperature: 0`, `default_b1`)
- Output: `ml/mwe/data/active/active-24k-labelled.jsonl`
- Sentences labelled: 24000
- Elapsed time: 98.3 min (5899.8 s)
- DeepSeek trigger rate: 37.9% (9094 of 24000)
- Phrase counts: 5617 unanimous (3 of 3), 22184 majority (2 of 3), 7755 single-vote (1 of 3, masked in training loss)
- Live API spend: $13.8744
- Total value including cache hits: $13.8744 (projected 12,000 sentences: $6.94)

## Per-language summary

| Lang | Sentences | DeepSeek rate | 3 of 3 | 2 of 3 | 1 of 3 | Non-name (>=2) | Names (>=2) | Parse err | Align fail |
| ---- | --------: | ------------: | -----: | -----: | -----: | -------------: | ----------: | --------: | ---------: |
| `en` |      2200 |         33.3% |    402 |   1930 |    514 |           1821 |         511 |         0 |         29 |
| `es` |      2800 |         45.1% |    941 |   2847 |   1208 |           2611 |        1177 |         0 |         61 |
| `ca` |      2800 |         43.5% |    965 |   2874 |   1261 |           2623 |        1216 |         1 |         86 |
| `fr` |      1500 |         38.3% |    391 |   1469 |    562 |           1355 |         505 |         0 |         90 |
| `de` |      2200 |         32.8% |    402 |   2011 |    567 |           1741 |         672 |         0 |         61 |
| `it` |      2200 |         45.0% |    551 |   1971 |    886 |           1811 |         711 |         0 |        103 |
| `pt` |      2200 |         39.7% |    572 |   2176 |    789 |           1901 |         847 |         0 |         88 |
| `nl` |      2800 |         32.4% |    426 |   2320 |    703 |           2138 |         608 |         0 |        110 |
| `pl` |      1150 |         39.0% |    202 |   1048 |    333 |           1013 |         237 |         0 |         37 |
| `sv` |      1500 |         29.1% |    253 |   1356 |    280 |           1342 |         267 |         0 |          8 |
| `ru` |      1500 |         34.5% |    273 |   1251 |    375 |           1166 |         358 |         0 |         49 |
| `uk` |      1150 |         35.3% |    239 |    931 |    277 |            802 |         368 |         0 |         22 |

## Per-model API usage

| Model                 | Live calls | Cache hits | Retries | Live spend | Total cost | Avg reason tok | Parse err | Align fail |
| --------------------- | ---------: | ---------: | ------: | ---------: | ---------: | -------------: | --------: | ---------: |
| `qwen4-35b-a3b`       |      24000 |          0 |       5 |    $5.4011 |    $5.4011 |            527 |         0 |        321 |
| `mistral-5-nano`      |      24000 |          0 |       4 |    $4.9455 |    $4.9455 |           1188 |         1 |        316 |
| `deepseek-v4.1-flash` |       9094 |          0 |       1 |    $3.5278 |    $3.5278 |           1356 |         0 |        107 |
