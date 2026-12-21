# Step 2A frozen eval pre-labelling report

- Date: 2026-12-20
- Mode: `full3` (`enforce_distillable_text: true`, `temperature: 0`, `default_b1`)
- Output: `ml/mwe/data/eval-prelabelled/*.json`
- Sentences labelled: 1400
- Elapsed time: 0.1 min (3.8 s)
- DeepSeek trigger rate: 100.0% (1400 of 1400)
- Phrase counts: 662 unanimous (3 of 3), 364 majority (2 of 3), 485 single-vote (1 of 3, masked in training loss)
- Live API spend: $0.0000
- Total value including cache hits: $0.7502 (projected 12,000 sentences: $6.43)

## Per-language summary

| Lang | Sentences | DeepSeek rate | 3 of 3 | 2 of 3 | 1 of 3 | Non-name (>=2) | Names (>=2) | Parse err | Align fail |
| ---- | --------: | ------------: | -----: | -----: | -----: | -------------: | ----------: | --------: | ---------: |
| `es` |       200 |        100.0% |    114 |     73 |    104 |             92 |          95 |         0 |         22 |
| `ca` |       200 |        100.0% |    118 |     46 |     92 |             87 |          77 |         0 |         22 |
| `de` |       200 |        100.0% |     84 |     39 |     45 |             75 |          48 |         0 |          2 |
| `it` |       200 |        100.0% |     76 |     53 |     87 |             81 |          48 |         0 |          5 |
| `pl` |       200 |        100.0% |    121 |     54 |     44 |            105 |          70 |         0 |          6 |
| `ru` |       200 |        100.0% |     86 |     51 |     69 |             93 |          44 |         0 |          2 |
| `uk` |       200 |        100.0% |     63 |     48 |     44 |             69 |          42 |         0 |          8 |

## Per-model API usage

| Model                 | Live calls | Cache hits | Retries | Live spend | Total cost | Avg reason tok | Parse err | Align fail |
| --------------------- | ---------: | ---------: | ------: | ---------: | ---------: | -------------: | --------: | ---------: |
| `qwen4-35b-a3b`       |          0 |       1400 |       0 |    $0.0000 |    $0.2534 |            401 |         0 |         25 |
| `mistral-5-nano`      |          0 |       1400 |       0 |    $0.0000 |    $0.1952 |            717 |         0 |         22 |
| `deepseek-v4.1-flash` |          0 |       1400 |       0 |    $0.0000 |    $0.3016 |            690 |         0 |         20 |
