# Step 1 corpus harvest and frozen eval report

- Date: 2026-12-20
- Paid LLM API spend: $0.00
- Languages: en, es, ca, fr, de, it, pt, nl, pl, sv, ru, uk (all 12 `AppLanguages`)
- Pilot file: `ml/mwe/data/pilot/pilot-12k.jsonl` (12000 sentences)
- Anti-leakage check: exact normalized hash and 5-gram overlap asserted zero for every pool and pilot sentence against its language's frozen eval set.

## Per-language counts

| Lang | Eval source           |  Val | Test | PARSEME train | Excluded NC | Dropped exact and 5-gram | Pool total | Pool sources (ud, tat, wiki) | Pool buckets (nat, enr, neg) | Pilot total |
| ---- | --------------------- | ---: | ---: | ------------: | ----------: | ------------------------ | ---------: | ---------------------------- | ---------------------------- | ----------: |
| `en` | PARSEME 1.1           | 1021 | 1021 |          1978 |        3015 | 1471 and 204             |      20000 | 6053, 8101, 5846             | 11969, 5002, 3029            |        1000 |
| `es` | stratified_unlabelled |  100 |  100 |             0 |           0 | 200 and 174              |      20000 | 10939, 5254, 3807            | 10000, 7000, 3000            |        1000 |
| `ca` | stratified_unlabelled |  100 |  100 |             0 |           0 | 200 and 115              |      20000 | 8797, 4947, 6256             | 10000, 7000, 3000            |        1000 |
| `fr` | PARSEME 2.0           |  186 |  186 |          3095 |           0 | 0 and 147                |      20000 | 8311, 6905, 4784             | 10000, 7000, 3000            |        1000 |
| `de` | stratified_unlabelled |  100 |  100 |             0 |           0 | 200 and 10               |      20000 | 11046, 5426, 3528            | 10000, 7000, 3000            |        1000 |
| `it` | stratified_unlabelled |  100 |  100 |             0 |           0 | 200 and 163              |      20000 | 2074, 10229, 7697            | 10916, 6748, 2336            |        1000 |
| `pt` | PARSEME 2.0           |   23 |   23 |           420 |           0 | 0 and 1                  |      20000 | 10676, 5470, 3854            | 10000, 7000, 3000            |        1000 |
| `nl` | PARSEME 2.0           |   50 |   50 |             0 |           0 | 98 and 3                 |      20000 | 5704, 9118, 5178             | 10000, 7000, 3000            |        1000 |
| `pl` | stratified_unlabelled |  100 |  100 |             0 |           0 | 200 and 27               |      20000 | 801, 11372, 7827             | 14802, 4301, 897             |        1000 |
| `sv` | PARSEME 2.0           |  239 |  239 |          4245 |           0 | 408 and 35               |      20000 | 3541, 9901, 6558             | 9657, 7330, 3013             |        1000 |
| `ru` | stratified_unlabelled |  100 |  100 |             0 |           0 | 200 and 26               |      20000 | 9824, 5803, 4373             | 15065, 1653, 3282            |        1000 |
| `uk` | stratified_unlabelled |  100 |  100 |             0 |           0 | 200 and 49               |      20000 | 3651, 9889, 6460             | 16066, 1751, 2183            |        1000 |

## Verified commercial-safe sources

Languages draw from Tatoeba (`CC BY 2.0 FR`), Universal Dependencies, and Wikimedia Wikipedia `20231101` (`CC BY-SA 4.0`) where available without HTTP 429 rate limiting. Exact per-language source counts appear above. No `CC BY-NC`, `CC BY-NC-SA`, or GPL treebanks are included.

| Lang | UD treebanks                                                                                                | PARSEME filter                                                      |
| ---- | ----------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- |
| `en` | UD_English-EWT (CC BY-SA 4.0)                                                                               | CC BY-SA 4.0 and CC BY-SA 3.0 (EWT and PUD only; LinES NC excluded) |
| `es` | UD_Spanish-AnCora (CC BY 4.0), UD_Spanish-GSD (CC BY-SA 4.0)                                                | none                                                                |
| `ca` | UD_Catalan-AnCora (CC BY 4.0)                                                                               | none                                                                |
| `fr` | UD_French-GSD (CC BY-SA 4.0), UD_French-Rhapsodie (CC BY-SA 4.0)                                            | LGPL-LR (Sequoia) and CC BY 4.0 (SELEXINI); fr-ud excluded          |
| `de` | UD_German-GSD (CC BY-SA 4.0), UD_German-HDT (CC BY-SA 4.0)                                                  | none                                                                |
| `it` | UD_Italian-ParlaMint (CC BY-SA 4.0), UD_Italian-PUD (CC BY-SA 3.0), UD_Italian-MarkIT (CC BY 4.0)           | none                                                                |
| `pt` | UD_Portuguese-Bosque (CC BY-SA 4.0), UD_Portuguese-GSD (CC BY-SA 4.0), UD_Portuguese-Porttinari (CC BY 4.0) | CC BY 4.0 (PARSEME 2.0 PT)                                          |
| `nl` | UD_Dutch-Alpino (CC BY-SA 4.0)                                                                              | CC BY-SA 4.0 (UD_Dutch-Alpino; any Lassy mention excluded)          |
| `pl` | UD_Polish-PUD (CC BY-SA 4.0)                                                                                | none                                                                |
| `sv` | UD_Swedish-Talbanken (CC BY-SA 4.0), UD_Swedish-PUD (CC BY-SA 4.0)                                          | CC BY-SA 4.0 (Talbanken and PUD; LinES NC excluded)                 |
| `ru` | UD_Russian-Taiga (CC BY-SA 4.0), UD_Russian-GSD (CC BY-SA 4.0)                                              | none                                                                |
| `uk` | UD_Ukrainian-ParlaMint (CC BY-SA 4.0), UD_Ukrainian-PUD (CC BY-SA 4.0)                                      | none                                                                |

## Explicitly excluded corpora

- `UD_English-GUM`, `UD_English-LinES`, and PARSEME English numeric LinES rows (`CC BY-NC-SA 4.0`).
- `UD_French-ParTUT` and PARSEME French `fr-ud` rows (`CC BY-NC-SA 4.0`).
- `UD_Italian-ISDT`, `UD_Italian-PoSTWITA`, `UD_Italian-VIT`, and `UD_Italian-ParTUT` (`CC BY-NC-SA`).
- `UD_Dutch-LassySmall` (its license file links to `by-nc-sa/4.0`).
- `UD_Polish-PDB` (`CC BY-NC-SA 4.0`) and `UD_Polish-LFG` (`GNU GPL 3.0`).
- `UD_Swedish-LinES` (`CC BY-NC-SA 4.0`).
- `UD_Russian-SynTagRus` (`CC BY-NC-SA 4.0`).
- `UD_Ukrainian-IU` (`CC BY-NC-SA 4.0`).
