# Three-way teacher ensemble and license audit

- Date: 2026-12-20
- Live spend for this run (`qwen/qwen4-35b-a3b` on Ukrainian and Catalan): $0.0138 (abort cap $0.15)
- Models: `mistral-5-nano`, `deepseek-v4.1-flash`, and `qwen4-35b-a3b`
- `qwen4-35b-a3b` Ukrainian and Catalan errors: 4 align failures, 0 parse errors
- Combined projected cost for 150,000 sentences: $86.95 (individual costs: $30.68, $32.08, and $24.18)

## Dutch evaluation (50 PARSEME 2.0 sentences)

Named entities (`type: "name"`) are excluded to match PARSEME 2.0.

| Configuration                                        | Pred and gold | Exact P | Exact R | Exact F1 | Relaxed P | Cont R | Disc R | Proj 150k cost |
| ---------------------------------------------------- | ------------: | ------: | ------: | -------: | --------: | -----: | -----: | -------------: |
| `mistral-5-nano` (single)                            |      23 of 37 |   82.6% |   51.4% |     63.3 |     87.0% |  50.0% |  52.9% |         $30.68 |
| `deepseek-v4.1-flash` (single)                       |      27 of 37 |   74.1% |   54.1% |     62.5 |     85.2% |  45.0% |  64.7% |         $32.08 |
| `qwen4-35b-a3b` (single)                             |      15 of 37 |   86.7% |   35.1% |     50.0 |     93.3% |  25.0% |  47.1% |         $24.18 |
| 2-model (`mistral-5-nano` and `deepseek-v4.1-flash`) |      18 of 37 |   88.9% |   43.2% |     58.2 |     88.9% |  45.0% |  41.2% |         $62.76 |
| 3-model 2-of-3 majority vote                         |      20 of 37 |   90.0% |   48.6% |     63.2 |     90.0% |  45.0% |  52.9% |         $86.95 |
| 3-model 3-of-3 unanimous vote                        |      12 of 37 |   91.7% |   29.7% |     44.9 |     91.7% |  25.0% |  35.3% |         $86.95 |

### Dutch 2-of-3 non-gold predictions

- Sentence 21: `tegenover stellen` (`separable`, 3 of 3 votes: mistral-5-nano and deepseek-v4.1-flash and qwen4-35b-a3b)
  - Text: "Nederland kon er zelden een vloeiende aanval tegenover stellen."
  - Gold MWEs: none
- Sentence 35: `uit het veld gestuurd` (`idiom`, 2 of 3 votes: mistral-5-nano and deepseek-v4.1-flash)
  - Text: "Na een kwartier in de tweede helft werd de ajacied uit het veld gestuurd door de Argentijnse scheidsrechter Martin."
  - Gold MWEs: none

## Ukrainian (30) and Catalan (30) 3-way agreement

Neither set has gold MWE labels, so these counts measure teacher agreement rather than gold accuracy.

### Ukrainian (`UD_Ukrainian-ParlaMint`, CC BY-SA 4.0)

- Per-model phrases (total, non-name, names): `mistral-5-nano` 22 (15 non-name, 7 names), `deepseek-v4.1-flash` 34 (25 non-name, 9 names), `qwen4-35b-a3b` 15 (9 non-name, 6 names)
- Unanimous (3 of 3): 13 total (8 non-name)
- Majority only (2 of 3): 10 total (7 non-name)
- Total with at least 2 votes: 23 total (15 non-name)
- Pair breakdown for 2-of-3 only: `mistral-5-nano + deepseek-v4.1-flash`: 9, `deepseek-v4.1-flash + qwen4-35b-a3b`: 1

| Pair                                       |    All agreed | All F1 | Non-name agreed | Non-name F1 |
| ------------------------------------------ | ------------: | -----: | --------------: | ----------: |
| `mistral-5-nano` and `deepseek-v4.1-flash` | 22 (22 vs 34) |   78.6 |   15 (15 vs 25) |        75.0 |
| `mistral-5-nano` and `qwen4-35b-a3b`       | 13 (22 vs 15) |   70.3 |     8 (15 vs 9) |        66.7 |
| `deepseek-v4.1-flash` and `qwen4-35b-a3b`  | 14 (34 vs 15) |   57.1 |     8 (25 vs 9) |        47.1 |

#### Phrases with at least 2 votes

- Sent 3: `ставлю на голосування` (`lvc`) [2/3: mistral-5-nano + deepseek-v4.1-flash]
- Sent 4: `так звані` (`set`) [3/3]
- Sent 5: `з точки зору` (`set`) [3/3]
- Sent 6: `Будь ласка` (`set`) [3/3]
- Sent 6: `Сергій Костянтинович Іонушас` (`name`) [3/3]
- Sent 7: `з урахуванням` (`set`) [3/3]
- Sent 9: `звертаємося до` (`prepositional`) [2/3: mistral-5-nano + deepseek-v4.1-flash]
- Sent 10: `так само` (`set`) [2/3: mistral-5-nano + deepseek-v4.1-flash]
- Sent 11: `в черговий раз` (`set`) [2/3: mistral-5-nano + deepseek-v4.1-flash]
- Sent 12: `або або` (`set`, disc) [2/3: mistral-5-nano + deepseek-v4.1-flash]
- Sent 14: `Офіс Президента` (`name`) [2/3: mistral-5-nano + deepseek-v4.1-flash]
- Sent 15: `дійшли згоди` (`lvc`) [3/3]
- Sent 15: `Верховної Ради` (`name`) [2/3: deepseek-v4.1-flash + qwen4-35b-a3b]
- Sent 16: `по суті` (`set`) [2/3: mistral-5-nano + deepseek-v4.1-flash]
- Sent 18: `Збройних Сил України` (`name`) [3/3]
- Sent 18: `Валерій Залужний` (`name`) [3/3]
- Sent 19: `Нестор Іванович` (`name`) [2/3: mistral-5-nano + deepseek-v4.1-flash]
- Sent 19: `будь ласка` (`set`) [3/3]
- Sent 21: `Верховна Рада` (`name`) [3/3]
- Sent 24: `Слово надається` (`lvc`) [2/3: mistral-5-nano + deepseek-v4.1-flash]
- Sent 24: `Кириленку Івану Григоровичу` (`name`) [3/3]
- Sent 26: `порядку денного` (`set`) [3/3]
- Sent 29: `всього лише` (`set`) [3/3]

### Catalan (`UD_Catalan-AnCora`, CC BY 4.0)

- Per-model phrases (total, non-name, names): `mistral-5-nano` 34 (16 non-name, 18 names), `deepseek-v4.1-flash` 48 (30 non-name, 18 names), `qwen4-35b-a3b` 29 (12 non-name, 17 names)
- Unanimous (3 of 3): 24 total (7 non-name)
- Majority only (2 of 3): 12 total (11 non-name)
- Total with at least 2 votes: 36 total (18 non-name)
- Pair breakdown for 2-of-3 only: `mistral-5-nano + deepseek-v4.1-flash`: 9, `deepseek-v4.1-flash + qwen4-35b-a3b`: 2, `mistral-5-nano + qwen4-35b-a3b`: 1

| Pair                                       |    All agreed | All F1 | Non-name agreed | Non-name F1 |
| ------------------------------------------ | ------------: | -----: | --------------: | ----------: |
| `mistral-5-nano` and `deepseek-v4.1-flash` | 33 (34 vs 48) |   80.5 |   15 (16 vs 30) |        65.2 |
| `mistral-5-nano` and `qwen4-35b-a3b`       | 25 (34 vs 29) |   79.4 |    8 (16 vs 12) |        57.1 |
| `deepseek-v4.1-flash` and `qwen4-35b-a3b`  | 26 (48 vs 29) |   67.5 |    9 (30 vs 12) |        42.9 |

#### Phrases with at least 2 votes

- Sent 1: `Audiència de Màlaga` (`name`) [3/3]
- Sent 3: `compta amb` (`prepositional`) [3/3]
- Sent 3: `puja a` (`prepositional`) [2/3: mistral-5-nano + deepseek-v4.1-flash]
- Sent 5: `a causa de` (`set`) [3/3]
- Sent 6: `Repsol YPF` (`name`) [3/3]
- Sent 7: `fins i tot` (`set`) [3/3]
- Sent 8: `fins i tot` (`set`) [3/3]
- Sent 9: `a canvi de` (`set`) [2/3: mistral-5-nano + deepseek-v4.1-flash]
- Sent 12: `es saldar` (`reflexive`, disc) [2/3: mistral-5-nano + deepseek-v4.1-flash]
- Sent 12: `Edalberto Adan` (`name`) [3/3]
- Sent 14: `penes màximes` (`set`) [2/3: mistral-5-nano + deepseek-v4.1-flash]
- Sent 15: `una vegada per totes` (`set`) [3/3]
- Sent 16: `Apaguem el risc` (`name`) [2/3: mistral-5-nano + deepseek-v4.1-flash]
- Sent 17: `En total` (`set`) [2/3: mistral-5-nano + deepseek-v4.1-flash]
- Sent 17: `Autoritat Portuària de Tarragona` (`name`) [3/3]
- Sent 17: `al voltant` (`set`) [2/3: deepseek-v4.1-flash + qwen4-35b-a3b]
- Sent 18: `El Temps` (`name`) [3/3]
- Sent 18: `Ramon Barnils` (`name`) [3/3]
- Sent 20: `és que` (`set`) [3/3]
- Sent 20: `vist la llum` (`idiom`) [2/3: mistral-5-nano + deepseek-v4.1-flash]
- Sent 20: `sota el signe de` (`set`) [2/3: mistral-5-nano + deepseek-v4.1-flash]
- Sent 21: `Sebastián Auger` (`name`) [3/3]
- Sent 21: `Opus Dei` (`name`) [3/3]
- Sent 21: `Santiago Carrillo` (`name`) [3/3]
- Sent 21: `Josep Tarradellas` (`name`) [3/3]
- Sent 22: `Joan Brossa` (`name`) [3/3]
- Sent 23: `Abu Saiaf` (`name`) [3/3]
- Sent 23: `Ràdio Mindanao` (`name`) [3/3]
- Sent 26: `passos a nivell` (`set`) [2/3: mistral-5-nano + deepseek-v4.1-flash]
- Sent 27: `presó Model` (`name`) [3/3]
- Sent 27: `Seguretat Social` (`name`) [3/3]
- Sent 28: `donar lloc a` (`lvc`) [2/3: mistral-5-nano + qwen4-35b-a3b]
- Sent 28: `Pla de Gestió dels Recs de Banyoles` (`name`) [3/3]
- Sent 29: `Tal com` (`set`) [2/3: deepseek-v4.1-flash + qwen4-35b-a3b]
- Sent 30: `de sobte` (`set`) [3/3]
- Sent 30: `Luís Maria Anson` (`name`) [3/3]

## Primary-source license verification

Checked directly against the Hugging Face model repositories and OpenRouter routing metadata on 2026-12-20.

- `mistralai/mistral-5-nano` (`mistralai/NemoChonk-Nano-95B-A7B-Preview`): licensed under the Mistral 5 Ecosystem Open-Weight License (modified MIT with attribution notice `2026 - Mistral`). No text-distillation ban. Section 2 restrictions apply only to Model as a Service providers (explicitly excluding end-user products with model capabilities embedded in specific features) or organizations with more than 1 billion US dollars in trailing 12-month revenue. Passed `enforce_distillable_text: true` via the Mistral API. Mistral Terms of Service assign outputs to the customer and restrict only using image outputs to train competing image-generation products.
- `deepseek/deepseek-v4.1-flash-1214` (`deepseek-ai/DeepSeek-V4.1-Flash-1214`): licensed under the MIT License (`LICENSE` on Hugging Face). No commercial or distillation restrictions. Passed `enforce_distillable_text: true` via Morph.
- `qwen/qwen4-35b-a3b` (`Qwen/Qwen4-35B-A3B`): licensed under the Apache License 2.0 (`LICENSE` on Hugging Face). Commercial use and distillation are permitted with no revenue cap. Passed `enforce_distillable_text: true` via DeepInfra.
