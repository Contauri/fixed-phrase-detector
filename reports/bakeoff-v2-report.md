# Hosted Teacher Bake-Off v2: Quoted Words + Newer/Reasoning Models

- **Date:** 2026-12-20
- **Total Bake-Off v2 spend:** **$1.1302**
- **Change vs v1:** Plain sentence input + quoted-word arrays (`"words": ["zich","populair","gemaakt"]`) aligned in code (zero integer-index math) + sharpened precision rule.

## 1. Distillability Audit (`enforce_distillable_text: true`)

| Model                          | Company  | Status   | Provider    | Format      | Reasoning? | Run in v2? |
| ------------------------------ | -------- | -------- | ----------- | ----------- | ---------- | ---------- |
| `qwen/qwen3-235b-a22b-2507`    | Alibaba  | **PASS** | DeepInfra   | json_schema | no         | yes        |
| `mistralai/mistral-large-2512` | Mistral  | **PASS** | Mistral     | json_schema | no         | yes        |
| `deepseek/deepseek-v3.2`       | DeepSeek | **PASS** | DeepInfra   | json_schema | no         | yes        |
| `deepseek/deepseek-r1-0528`    | DeepSeek | **PASS** | Featherless | json_schema | yes        | yes        |
| `qwen/qwen3.8-flash`           | Alibaba  | **PASS** | Alibaba     | json_schema | yes        | yes        |
| `qwen/qwen3.5-397b-a17b`       | Alibaba  | **PASS** | Parasail    | json_schema | yes        | yes        |
| `qwen/qwen3.5-122b-a10b`       | Alibaba  | **PASS** | Alibaba     | json_schema | yes        | no         |
| `mistralai/mistral-large-4-0`  | Mistral  | **PASS** | Mistral     | json_schema | yes        | no         |
| `moonshotai/kimi-k2.5`         | Moonshot | **PASS** | Azure       | json_schema | yes        | no         |

## 2. Dutch (`nl`, 50 PARSEME 2.0 Sentences) — Single Models

Named entities (`type: "name"`) excluded to match PARSEME 2.0.

| Model               | Pred / Gold | Exact P | Exact R | **Exact F1** | Relaxed P | Relaxed F1 | Cont / Disc R | Align Fail / Parse Err | p50 ms | Avg Out (Reason) | **Proj 150k Cost** | **Proj 150k Time** |
| ------------------- | ----------: | ------: | ------: | -----------: | --------: | ---------: | ------------- | ---------------------- | -----: | ---------------- | -----------------: | -----------------: |
| **qwen3-235b**      |     32 / 37 |   28.1% |   24.3% |     **26.1** |     43.8% |       40.6 | 20.0% / 29.4% | 6 / 0                  |   1014 | 20 (0)           |         **$13.99** |              1.5 h |
| **mistral-large-3** |     50 / 37 |   34.0% |   45.9% |     **39.1** |     42.0% |       48.3 | 50.0% / 41.2% | 10 / 0                 |    790 | 33 (0)           |         **$66.04** |              1.1 h |
| **deepseek-v3.2**   |     27 / 37 |   51.9% |   37.8% |     **43.8** |     63.0% |       53.1 | 35.0% / 41.2% | 6 / 0                  |   1678 | 24 (0)           |         **$25.34** |              2.6 h |
| **deepseek-r1**     |     37 / 37 |   45.9% |   45.9% |     **45.9** |     51.4% |       51.4 | 45.0% / 47.1% | 4 / 0                  |   1002 | 277 (253)        |        **$186.09** |              6.7 h |
| **qwen3.8-flash**   |     25 / 37 |   68.0% |   45.9% |     **54.8** |     80.0% |       64.5 | 40.0% / 52.9% | 1 / 0                  |  13406 | 1486 (1467)      |        **$129.65** |             30.4 h |
| **qwen3.5-397b**    |     20 / 37 |   80.0% |   43.2% |     **56.1** |     90.0% |       63.2 | 30.0% / 58.8% | 1 / 0                  |  41245 | 4591 (4572)      |       **$2553.99** |             54.8 h |

### v1 (Token IDs) vs v2 (Quoted Words) Delta

| Model               | v1 Exact F1 (P / R)  | v2 Exact F1 (P / R)      |  Delta F1 | v1 Relaxed P | v2 Relaxed P |
| ------------------- | -------------------- | ------------------------ | --------: | -----------: | -----------: |
| **qwen3-235b**      | 13.0 (12.5% / 13.5%) | **26.1** (28.1% / 24.3%) | **+13.1** |        42.5% |    **43.8%** |
| **mistral-large-3** | 16.5 (14.6% / 18.9%) | **39.1** (34.0% / 45.9%) | **+22.6** |        35.4% |    **42.0%** |

## 3. Cross-Company 2-Teacher Consensus on Dutch (`nl`, 50 Sentences)

| Pair                                | Companies          | Agreed / Gold | **Exact P** | **Relaxed P** | Exact R | **Exact F1** | Combined 150k Cost |
| ----------------------------------- | ------------------ | ------------: | ----------: | ------------: | ------: | -----------: | -----------------: |
| **deepseek-r1 ∩ qwen3.8-flash**     | DeepSeek ∩ Alibaba |       15 / 37 |   **80.0%** |     **86.7%** |   32.4% |     **46.2** |        **$315.74** |
| **deepseek-v3.2 ∩ qwen3.8-flash**   | DeepSeek ∩ Alibaba |       14 / 37 |   **85.7%** |     **85.7%** |   32.4% |     **47.1** |        **$155.00** |
| **mistral-large-3 ∩ deepseek-r1**   | Mistral ∩ DeepSeek |       16 / 37 |   **75.0%** |     **75.0%** |   32.4% |     **45.3** |        **$252.13** |
| **mistral-large-3 ∩ qwen3.5-397b**  | Mistral ∩ Alibaba  |       10 / 37 |  **100.0%** |    **100.0%** |   27.0% |     **42.6** |       **$2620.03** |
| **mistral-large-3 ∩ qwen3.8-flash** | Mistral ∩ Alibaba  |       12 / 37 |   **83.3%** |     **91.7%** |   27.0% |     **40.8** |        **$195.69** |
| **deepseek-r1 ∩ qwen3.5-397b**      | DeepSeek ∩ Alibaba |       13 / 37 |   **76.9%** |     **84.6%** |   27.0% |     **40.0** |       **$2740.08** |
| **deepseek-v3.2 ∩ qwen3.5-397b**    | DeepSeek ∩ Alibaba |       12 / 37 |   **83.3%** |     **83.3%** |   27.0% |     **40.8** |       **$2579.33** |
| **mistral-large-3 ∩ deepseek-v3.2** | Mistral ∩ DeepSeek |       14 / 37 |   **71.4%** |     **78.6%** |   27.0% |     **39.2** |         **$91.39** |
| **qwen3-235b ∩ mistral-large-3**    | Alibaba ∩ Mistral  |       13 / 37 |   **61.5%** |     **76.9%** |   21.6% |     **32.0** |         **$80.04** |
| **qwen3-235b ∩ deepseek-v3.2**      | Alibaba ∩ DeepSeek |       10 / 37 |   **70.0%** |     **80.0%** |   18.9% |     **29.8** |         **$39.34** |
| **qwen3-235b ∩ deepseek-r1**        | Alibaba ∩ DeepSeek |       10 / 37 |   **70.0%** |     **70.0%** |   18.9% |     **29.8** |        **$200.09** |

> Reference context from #967 (different NL slices): `gemini-decision-2` Mode 1 = 54.5 F1 (Mode 2 = 96.6% relaxed P); Claude Opus 5.5 = 70 F1 (75% P / 66% R).

## 4. Top Pair (`deepseek-r1 ∩ qwen3.8-flash`) on Ukrainian (30) & Catalan (30)

- **Ukrainian agreement:** 11 agreed (45 vs 26, F1 = **31.0**)
- **Catalan agreement:** 16 agreed (65 vs 34, F1 = **32.3**)

### Agreed Ukrainian Phrases

- Sent 3: `ставлю на голосування` (`lvc`)
- Sent 4: `Так от` (`set`)
- Sent 4: `так звані` (`set`)
- Sent 5: `з точки зору` (`set`)
- Sent 6: `Будь ласка` (`set`)
- Sent 15: `дійшли згоди` (`lvc`)
- Sent 16: `по суті` (`set`)
- Sent 18: `Валерій Залужний` (`name`)
- Sent 18: `станом на зараз` (`set`)
- Sent 21: `Верховна Рада` (`name`)
- Sent 26: `порядку денного` (`set`)

### Agreed Catalan Phrases

- Sent 3: `compta amb` (`prepositional`)
- Sent 5: `a causa de` (`set`)
- Sent 7: `fins i tot` (`set`)
- Sent 8: `fins i tot` (`set`)
- Sent 12: `es saldar` (`reflexive`, disc)
- Sent 15: `una vegada per totes` (`set`)
- Sent 15: `mirat de` (`prepositional`, disc)
- Sent 18: `El Temps` (`name`)
- Sent 18: `Ramon Barnils` (`name`)
- Sent 18: `per escrit` (`set`)
- Sent 21: `Josep Tarradellas` (`name`)
- Sent 22: `Joan Brossa` (`name`)
- Sent 27: `presó Model` (`name`)
- Sent 27: `Seguretat Social` (`name`)
- Sent 29: `Tal com` (`set`)
- Sent 30: `Luís Maria Anson` (`name`)

## 5. Sample Dutch Predictions vs Gold (`deepseek-r1` & `qwen3.8-flash`)

- **S0:** _"Als dan de tweede valt, is het heel moeilijk de derde erop te houden. ''"_
  - Gold: (none)
  - `deepseek-r1`: (none)
  - `qwen3.8-flash`: "Als dan"
- **S1:** _"Oranje, topscorer in het kaarten-klassement, had zich tijdens het toernooi niet populair gemaakt."_
  - Gold: "zich populair gemaakt" (VID)
  - `deepseek-r1`: "zich populair gemaakt", "tijdens het toernooi"
  - `qwen3.8-flash`: "zich populair gemaakt"
- **S4:** _"Ze zocht contact met ploegleider Zijlaard die adviseerde te gokken op de sprint."_
  - Gold: "gokken op" (IAV)
  - `deepseek-r1`: "zocht contact", "gokken op"
  - `qwen3.8-flash`: "gokken op"
- **S5:** _"Maar de meeste pijn deed het gedesillusioneerde Oranje zichzelf."_
  - Gold: "de meeste" (DetID), "pijn deed" (LVC.cause)
  - `deepseek-r1`: "pijn deed"
  - `qwen3.8-flash`: "pijn deed"
- **S6:** _"Van der Schans hield zich kranig na dé teleurstelling in zijn hippische carrière."_
  - Gold: "hield zich kranig" (VID)
  - `deepseek-r1`: "hield zich kranig"
  - `qwen3.8-flash`: "hield zich kranig"
- **S9:** _"En toch overheerste na afloop bij de betrokkenen nuchterheid en tevredenheid."_
  - Gold: "na afloop" (AdvID)
  - `deepseek-r1`: "na afloop"
  - `qwen3.8-flash`: "na afloop"
- **S10:** _"Tot halverwege de koers had Van Alebeek moeite om zich volledig te concentreren op de wedstrijd."_
  - Gold: "had moeite" (LVC.full), "zich concentreren" (IRV), "zich concentreren op" (IAV)
  - `deepseek-r1`: "Tot halverwege", "moeite om", "zich concentreren"
  - `qwen3.8-flash`: (none)
- **S11:** _"In nog geen dertig seconden verspeelde springruiter Wout-Jan van der Schans gistermiddag de Europese titel die lonkend op hem lag te wachten."_
  - Gold: "nog geen" (AdvID), "op wachten" (IAV)
  - `deepseek-r1`: "op te wachten"
  - `qwen3.8-flash`: "op wachten"
