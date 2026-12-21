# Hosted Open-Weight Teacher Bake-Off (OpenRouter, `enforce_distillable_text: true`)

- **Date:** 2026-12-20
- **Total bake-off spend:** **$0.0712** (well under $15 key cap)
- **Datasets (110 sentences per model, all commercial-safe):** Dutch PARSEME 2.0 (50 sents), Ukrainian ParlaMint CC BY-SA 4.0 (30 sents), Catalan AnCora CC BY 4.0 (30 sents)

## 1. Model Matrix (Cost, Speed, Distillability & 150k Projection)

| Model                 | Company | Licence    | Provider       | Format        | p50 / p95 ms | Avg In/Out Tok | Cost (110 sents) | **Proj 150k Cost** | **Proj 150k Time (@32 conc)** | Parse Err / Inv Span |
| --------------------- | ------- | ---------- | -------------- | ------------- | ------------ | -------------- | ---------------: | -----------------: | ----------------------------: | -------------------- |
| **qwen3-235b**        | Alibaba | Apache 2.0 | Parasail       | `json_schema` | 1234 / 4714  | 1064 / 24      |          $0.0127 |         **$17.30** |                     **2.5 h** | 0 / 1                |
| **mistral-small-3.2** | Mistral | Apache 2.0 | DeepInfra      | `json_schema` | 892 / 3925   | 1036 / 25      |          $0.0098 |         **$13.43** |                     **1.7 h** | 0 / 16               |
| **mistral-large-3**   | Mistral | Apache 2.0 | Amazon Bedrock | `json_schema` | 727 / 1269   | 1036 / 32      |          $0.0487 |         **$66.39** |                     **1.0 h** | 0 / 30               |

> **Skipped (failed distillability or JSON probe):** `openai/gpt-oss-120b`, `z-ai/glm-5.3-flash`

## 2. Dutch (`nl`, 50 PARSEME 2.0 Sentences) — Objective Benchmark

Named entities (`type: "name"`) excluded to match PARSEME 2.0.

### Single Models

| Model                 | Pred / Gold | Exact P | Exact R | **Exact F1** | Relaxed P | Relaxed F1 | Cont R / Disc R |
| --------------------- | ----------: | ------: | ------: | -----------: | --------: | ---------: | --------------- |
| **qwen3-235b**        |     40 / 37 |   12.5% |   13.5% |     **13.0** |     42.5% |       44.2 | 15.0% / 11.8%   |
| **mistral-small-3.2** |     32 / 37 |    9.4% |    8.1% |      **8.7** |     34.4% |       31.9 | 5.0% / 11.8%    |
| **mistral-large-3**   |     48 / 37 |   14.6% |   18.9% |     **16.5** |     35.4% |       40.0 | 20.0% / 17.6%   |

### Cross-Company 2-Teacher Consensus (`Model A ∩ Model B`)

| Pair                               | Companies         | Agreed / Gold | **Exact P** | **Relaxed P** | Exact R | Exact F1 | Combined 150k Cost |
| ---------------------------------- | ----------------- | ------------: | ----------: | ------------: | ------: | -------: | -----------------: |
| **qwen3-235b ∩ mistral-large-3**   | Alibaba ∩ Mistral |       15 / 37 |   **26.7%** |     **60.0%** |   10.8% |     15.4 |         **$83.69** |
| **qwen3-235b ∩ mistral-small-3.2** | Alibaba ∩ Mistral |        8 / 37 |   **25.0%** |     **62.5%** |    5.4% |      8.9 |         **$30.73** |

## 3. Ukrainian (`uk`, 30 Sentences) & Catalan (`ca`, 30 Sentences) — Agreement

### Ukrainian Pairwise Agreement

| Pair                               | `A` phrases | `B` phrases | Agreed |   F1 |
| ---------------------------------- | ----------: | ----------: | -----: | ---: |
| **qwen3-235b ∩ mistral-large-3**   |          28 |          30 |     10 | 34.5 |
| **qwen3-235b ∩ mistral-small-3.2** |          28 |          19 |      8 | 34.0 |

### Catalan Pairwise Agreement

| Pair                               | `A` phrases | `B` phrases | Agreed |   F1 |
| ---------------------------------- | ----------: | ----------: | -----: | ---: |
| **qwen3-235b ∩ mistral-large-3**   |          47 |          61 |     12 | 22.2 |
| **qwen3-235b ∩ mistral-small-3.2** |          47 |          38 |      7 | 16.5 |

### Agreed Ukrainian Phrases for Top NL Pair (`qwen3-235b ∩ mistral-large-3`)

- Sent 4: `Так от` (`set`)
- Sent 6: `Будь ласка` (`set`)
- Sent 6: `Сергій Костянтинович Іонушас` (`name`)
- Sent 10: `від самого початку` (`set`)
- Sent 14: `Офіс Президента` (`name`)
- Sent 18: `Головнокомандувач Збройних Сил України` (`name`)
- Sent 19: `будь ласка` (`set`)
- Sent 21: `Верховна Рада` (`name`)
- Sent 21: `Президент Зеленський` (`name`)
- Sent 26: `порядку денного` (`set`)

### Agreed Catalan Phrases for Top NL Pair (`qwen3-235b ∩ mistral-large-3`)

- Sent 3: `compta amb` (`prepositional`)
- Sent 12: `Ahir mateix` (`set`)
- Sent 15: `una vegada per totes` (`set`)
- Sent 17: `En total` (`set`)
- Sent 17: `al voltant dels` (`set`)
- Sent 21: `Josep Tarradellas` (`name`)
- Sent 22: `Joan Brossa` (`name`)
- Sent 24: `Per a finals de maig` (`set`)
- Sent 27: `presó Model` (`name`)
- Sent 27: `Seguretat Social` (`name`)
- Sent 30: `de sobte` (`set`)
- Sent 30: `Luís Maria Anson` (`name`)

## 4. Ukrainian Comparison vs Local Ollama `qwen3:14b`

| Hosted Model          | vs local `think:false` (30 sents, F1) | vs local `think:true` (first 10 sents, F1) |
| --------------------- | ------------------------------------: | -----------------------------------------: |
| **qwen3-235b**        |                       36.0 (9 agreed) |                            16.0 (2 agreed) |
| **mistral-small-3.2** |                       19.5 (4 agreed) |                            12.5 (1 agreed) |
| **mistral-large-3**   |                       34.6 (9 agreed) |                            30.8 (4 agreed) |
