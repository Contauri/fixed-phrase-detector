# Hosted teacher bake-off v3: December 2026 cheap and fast models

- **Date:** 2026-12-20
- **Total Bake-Off v3 live spend:** **$0.3002** (abort cap $1.00)
- **Prompt and alignment:** Exact v2 quoted-word prompt, JSON schema, and smallest-span subsequence aligner on the same 50 Dutch PARSEME 2.0 sentences.
- **Carryover baseline from v2 ($0 extra):** `qwen3.8-flash`, `deepseek-v3.2`.

## 1. Probe audit (`enforce_distillable_text: true`, cap $0.008/sent)

| Model                               | Company         | Status                 | Provider  | Format      | Reasoning? | Probe cost | Run on NL(50)? |
| ----------------------------------- | --------------- | ---------------------- | --------- | ----------- | ---------- | ---------: | -------------- |
| `qwen/qwen4-35b-a3b`                | Alibaba         | **PASS**               | DeepInfra | json_schema | yes        |  $0.000223 | yes            |
| `deepseek/deepseek-v4.1-flash-1214` | DeepSeek        | **PASS**               | Morph     | json_schema | yes        |  $0.000253 | yes            |
| `mistralai/mistral-5-flash`         | Mistral         | **PASS**               | Mistral   | json_schema | yes        |  $0.000690 | yes            |
| `mistralai/mistral-5-nano`          | Mistral         | **PASS**               | Mistral   | json_schema | yes        |  $0.000156 | yes            |
| `google/gemma-4-26b-a4b-it`         | Google          | SKIP (not distillable) | —         | —           | —          |          — | no             |
| `google/gemma-4-31b-it`             | Google          | SKIP (not distillable) | —         | —           | —          |          — | no             |
| `prime-intellect/intellect-4`       | Prime Intellect | SKIP (not distillable) | —         | —           | —          |          — | no             |
| `reflection/beam-1.0-501b-a23b`     | Reflection      | SKIP (not distillable) | —         | —           | —          |          — | no             |
| `deepseek/deepseek-v4-pro-0813`     | DeepSeek        | **PASS**               | Wafer     | json_schema | no         |  $0.001037 | yes            |

## 2. Combined Dutch leaderboard (v2 + v3, 50 PARSEME 2.0 sentences)

Named entities (`type: "name"`) excluded to match PARSEME 2.0. Sorted by Exact F1.

| Model                   | Run | Pred / Gold | Exact P | Exact R | **Exact F1** | Relaxed P | Cont / Disc R | Align fail / Parse err | p50 / p95 ms  | Avg out (reason) | **Proj 150k cost** | **F1 / $** | Proj 150k time @32c |
| ----------------------- | --- | ----------: | ------: | ------: | -----------: | --------: | ------------- | ---------------------- | ------------- | ---------------- | -----------------: | ---------: | ------------------: |
| **mistral-5-nano**      | v3  |     23 / 37 |   82.6% |   51.4% |     **63.3** |     87.0% | 50.0% / 52.9% | 1 / 0                  | 1845 / 18403  | 1073 (1054)      |         **$30.68** |       2.06 |               5.3 h |
| **deepseek-v4.1-flash** | v3  |     27 / 37 |   74.1% |   54.1% |     **62.5** |     85.2% | 45.0% / 64.7% | 1 / 0                  | 2262 / 8288   | 510 (494)        |         **$32.08** |       1.95 |               3.6 h |
| **deepseek-v4-pro**     | v3  |     19 / 37 |   89.5% |   45.9% |     **60.7** |     89.5% | 40.0% / 52.9% | 4 / 0                  | 3038 / 46997  | 1009 (991)       |        **$687.00** |       0.09 |              15.9 h |
| **mistral-5-flash**     | v3  |     31 / 37 |   64.5% |   54.1% |     **58.8** |     74.2% | 50.0% / 58.8% | 0 / 0                  | 3519 / 12845  | 519 (499)        |         **$33.70** |       1.75 |               6.2 h |
| **qwen3.8-flash**       | v2  |     25 / 37 |   68.0% |   45.9% |     **54.8** |     80.0% | 40.0% / 52.9% | 1 / 0                  | 13406 / 53990 | 1486 (1467)      |        **$129.65** |       0.42 |              30.4 h |
| **qwen4-35b-a3b**       | v3  |     15 / 37 |   86.7% |   35.1% |     **50.0** |     93.3% | 25.0% / 47.1% | 0 / 0                  | 1222 / 5127   | 353 (336)        |         **$24.18** |       2.07 |               2.2 h |
| **deepseek-v3.2**       | v2  |     27 / 37 |   51.9% |   37.8% |     **43.8** |     63.0% | 35.0% / 41.2% | 6 / 0                  | 1678 / 4304   | 24 (0)           |         **$25.34** |       1.73 |               2.6 h |

## 3. Combined cross-company 2-teacher consensus (Dutch, 50 sentences)

Showing all cross-company pairs sorted by Exact F1, then Relaxed P, then combined cost.

| Pair                                      | Companies          | New? | Under $150? | Agreed / Gold | **Exact P** | **Relaxed P** | Exact R | **Exact F1** | Cont / Disc R | **Combined 150k cost** |
| ----------------------------------------- | ------------------ | ---- | ----------- | ------------: | ----------: | ------------: | ------: | -----------: | ------------- | ---------------------: |
| **mistral-5-nano ∩ deepseek-v4.1-flash**  | Mistral ∩ DeepSeek | yes  | yes         |       18 / 37 |   **88.9%** |     **88.9%** |   43.2% |     **58.2** | 45.0% / 41.2% |             **$62.76** |
| **deepseek-v4.1-flash ∩ mistral-5-flash** | DeepSeek ∩ Mistral | yes  | yes         |       23 / 37 |   **73.9%** |     **87.0%** |   45.9% |     **56.7** | 40.0% / 52.9% |             **$65.78** |
| **mistral-5-nano ∩ qwen3.8-flash**        | Mistral ∩ Alibaba  | yes  | no          |       19 / 37 |   **84.2%** |     **84.2%** |   43.2% |     **57.1** | 40.0% / 47.1% |            **$160.34** |
| **mistral-5-flash ∩ deepseek-v4-pro**     | Mistral ∩ DeepSeek | yes  | no          |       15 / 37 |   **93.3%** |     **93.3%** |   37.8% |     **53.8** | 35.0% / 41.2% |            **$720.69** |
| **mistral-5-flash ∩ qwen3.8-flash**       | Mistral ∩ Alibaba  | yes  | no          |       23 / 37 |   **69.6%** |     **82.6%** |   43.2% |     **53.3** | 40.0% / 47.1% |            **$163.35** |
| **qwen4-35b-a3b ∩ deepseek-v4.1-flash**   | Alibaba ∩ DeepSeek | yes  | yes         |       14 / 37 |   **92.9%** |     **92.9%** |   35.1% |     **51.0** | 25.0% / 47.1% |             **$56.26** |
| **qwen4-35b-a3b ∩ mistral-5-flash**       | Alibaba ∩ Mistral  | yes  | yes         |       14 / 37 |   **92.9%** |     **92.9%** |   35.1% |     **51.0** | 25.0% / 47.1% |             **$57.88** |
| **mistral-5-nano ∩ deepseek-v4-pro**      | Mistral ∩ DeepSeek | yes  | no          |       14 / 37 |   **92.9%** |     **92.9%** |   35.1% |     **51.0** | 35.0% / 35.3% |            **$717.68** |
| **deepseek-v4-pro ∩ qwen3.8-flash**       | DeepSeek ∩ Alibaba | yes  | no          |       14 / 37 |   **92.9%** |     **92.9%** |   35.1% |     **51.0** | 30.0% / 41.2% |            **$816.65** |
| **deepseek-v4.1-flash ∩ qwen3.8-flash**   | DeepSeek ∩ Alibaba | yes  | no          |       20 / 37 |   **75.0%** |     **90.0%** |   40.5% |     **52.6** | 35.0% / 47.1% |            **$161.73** |
| **mistral-5-nano ∩ deepseek-v3.2**        | Mistral ∩ DeepSeek | yes  | yes         |       15 / 37 |   **86.7%** |     **86.7%** |   35.1% |     **50.0** | 35.0% / 35.3% |             **$56.03** |
| **qwen3.8-flash ∩ deepseek-v3.2**         | Alibaba ∩ DeepSeek | v2   | no          |       14 / 37 |   **85.7%** |     **85.7%** |   32.4% |     **47.1** | 30.0% / 35.3% |            **$155.00** |
| **mistral-5-flash ∩ deepseek-v3.2**       | Mistral ∩ DeepSeek | yes  | yes         |       17 / 37 |   **76.5%** |     **76.5%** |   35.1% |     **48.1** | 35.0% / 35.3% |             **$59.04** |
| **mistral-5-nano ∩ qwen4-35b-a3b**        | Mistral ∩ Alibaba  | yes  | yes         |       12 / 37 |   **91.7%** |     **91.7%** |   29.7% |     **44.9** | 25.0% / 35.3% |             **$54.87** |
| **qwen4-35b-a3b ∩ deepseek-v4-pro**       | Alibaba ∩ DeepSeek | yes  | no          |       12 / 37 |   **91.7%** |     **91.7%** |   29.7% |     **44.9** | 20.0% / 41.2% |            **$711.18** |
| **qwen4-35b-a3b ∩ deepseek-v3.2**         | Alibaba ∩ DeepSeek | yes  | yes         |       12 / 37 |   **83.3%** |     **91.7%** |   27.0% |     **40.8** | 25.0% / 29.4% |             **$49.53** |

## 4. Top under-$150 pair (`mistral-5-nano ∩ deepseek-v4.1-flash`) on Ukrainian (30) and Catalan (30)

- **Combined 150k cost:** **$62.76**
- **Ukrainian agreement:** 22 agreed (22 vs 34, F1 = **78.6**)
- **Catalan agreement:** 33 agreed (34 vs 48, F1 = **80.5**)

### Agreed Ukrainian phrases

- Sent 3: `ставлю на голосування` (`lvc`)
- Sent 4: `так звані` (`set`)
- Sent 5: `з точки зору` (`set`)
- Sent 6: `Будь ласка` (`set`)
- Sent 6: `Сергій Костянтинович Іонушас` (`name`)
- Sent 7: `з урахуванням` (`set`)
- Sent 9: `звертаємося до` (`prepositional`)
- Sent 10: `так само` (`set`)
- Sent 11: `в черговий раз` (`set`)
- Sent 12: `або або` (`set`, disc)
- Sent 14: `Офіс Президента` (`name`)
- Sent 15: `дійшли згоди` (`lvc`)
- Sent 16: `по суті` (`set`)
- Sent 18: `Збройних Сил України` (`name`)
- Sent 18: `Валерій Залужний` (`name`)
- Sent 19: `Нестор Іванович` (`name`)
- Sent 19: `будь ласка` (`set`)
- Sent 21: `Верховна Рада` (`name`)
- Sent 24: `Слово надається` (`lvc`)
- Sent 24: `Кириленку Івану Григоровичу` (`name`)
- Sent 26: `порядку денного` (`set`)
- Sent 29: `всього лише` (`set`)

### Agreed Catalan phrases

- Sent 1: `Audiència de Màlaga` (`name`)
- Sent 3: `compta amb` (`prepositional`)
- Sent 3: `puja a` (`prepositional`)
- Sent 5: `a causa de` (`set`)
- Sent 6: `Repsol YPF` (`name`)
- Sent 7: `fins i tot` (`set`)
- Sent 8: `fins i tot` (`set`)
- Sent 9: `a canvi de` (`set`)
- Sent 12: `es saldar` (`reflexive`, disc)
- Sent 12: `Edalberto Adan` (`name`)
- Sent 14: `penes màximes` (`set`)
- Sent 15: `una vegada per totes` (`set`)
- Sent 16: `Apaguem el risc` (`name`)
- Sent 17: `En total` (`set`)
- Sent 17: `Autoritat Portuària de Tarragona` (`name`)
- Sent 18: `El Temps` (`name`)
- Sent 18: `Ramon Barnils` (`name`)
- Sent 20: `és que` (`set`)
- Sent 20: `vist la llum` (`idiom`)
- Sent 20: `sota el signe de` (`set`)
- Sent 21: `Sebastián Auger` (`name`)
- Sent 21: `Opus Dei` (`name`)
- Sent 21: `Santiago Carrillo` (`name`)
- Sent 21: `Josep Tarradellas` (`name`)
- Sent 22: `Joan Brossa` (`name`)
- Sent 23: `Abu Saiaf` (`name`)
- Sent 23: `Ràdio Mindanao` (`name`)
- Sent 26: `passos a nivell` (`set`)
- Sent 27: `presó Model` (`name`)
- Sent 27: `Seguretat Social` (`name`)
- Sent 28: `Pla de Gestió dels Recs de Banyoles` (`name`)
- Sent 30: `de sobte` (`set`)
- Sent 30: `Luís Maria Anson` (`name`)
