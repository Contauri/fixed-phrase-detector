# Step 4 Dutch teacher eval pre-labelling report

- Date: 2026-12-20
- Mode: `full3` (`enforce_distillable_text: true`, `temperature: 0`, `default_b1`)
- Output: `ml/mwe/data/eval-prelabelled/*.json`
- Sentences labelled: 200
- Elapsed time: 0.8 min (49.3 s)
- DeepSeek trigger rate: 100.0% (200 of 200)
- Phrase counts: 53 unanimous (3 of 3), 30 majority (2 of 3), 40 single-vote (1 of 3, masked in training loss)
- Live API spend: $0.0733
- Total value including cache hits: $0.0733 (projected 12,000 sentences: $4.40)

## Per-language summary

| Lang | Sentences | DeepSeek rate | 3 of 3 | 2 of 3 | 1 of 3 | Non-name (>=2) | Names (>=2) | Parse err | Align fail |
| ---- | --------: | ------------: | -----: | -----: | -----: | -------------: | ----------: | --------: | ---------: |
| `nl` |       200 |        100.0% |     53 |     30 |     40 |             49 |          34 |         0 |          2 |

## Per-model API usage

| Model                 | Live calls | Cache hits | Retries | Live spend | Total cost | Avg reason tok | Parse err | Align fail |
| --------------------- | ---------: | ---------: | ------: | ---------: | ---------: | -------------: | --------: | ---------: |
| `qwen4-35b-a3b`       |        200 |          0 |       0 |    $0.0260 |    $0.0260 |            270 |         0 |          0 |
| `mistral-5-nano`      |        200 |          0 |       0 |    $0.0201 |    $0.0201 |            454 |         0 |          2 |
| `deepseek-v4.1-flash` |        200 |          0 |       0 |    $0.0272 |    $0.0272 |            356 |         0 |          0 |
