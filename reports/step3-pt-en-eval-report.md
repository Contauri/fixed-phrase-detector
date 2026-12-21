# Step 2A frozen eval pre-labelling report

- Date: 2026-12-20
- Mode: `full3` (`enforce_distillable_text: true`, `temperature: 0`, `default_b1`)
- Output: `ml/mwe/data/eval-prelabelled/*.json`
- Sentences labelled: 400
- Elapsed time: 2.3 min (140.3 s)
- DeepSeek trigger rate: 100.0% (400 of 400)
- Phrase counts: 202 unanimous (3 of 3), 79 majority (2 of 3), 131 single-vote (1 of 3, masked in training loss)
- Live API spend: $0.1906
- Total value including cache hits: $0.1906 (projected 12,000 sentences: $5.72)

## Per-language summary

| Lang | Sentences | DeepSeek rate | 3 of 3 | 2 of 3 | 1 of 3 | Non-name (>=2) | Names (>=2) | Parse err | Align fail |
| ---- | --------: | ------------: | -----: | -----: | -----: | -------------: | ----------: | --------: | ---------: |
| `en` |       200 |        100.0% |     84 |     43 |     56 |             82 |          45 |         0 |          3 |
| `pt` |       200 |        100.0% |    118 |     36 |     75 |             79 |          75 |         0 |         12 |

## Per-model API usage

| Model                 | Live calls | Cache hits | Retries | Live spend | Total cost | Avg reason tok | Parse err | Align fail |
| --------------------- | ---------: | ---------: | ------: | ---------: | ---------: | -------------: | --------: | ---------: |
| `qwen4-35b-a3b`       |        400 |          0 |       0 |    $0.0622 |    $0.0622 |            312 |         0 |          7 |
| `mistral-5-nano`      |        400 |          0 |       0 |    $0.0522 |    $0.0522 |            632 |         0 |          6 |
| `deepseek-v4.1-flash` |        400 |          0 |       0 |    $0.0762 |    $0.0762 |            580 |         0 |          2 |
