# Gemini Decision 2 Benchmark for Contauri #967

- **Model:** `gemini-decision-2` via Google AI Studio Decisions API (`https://generativelanguage.googleapis.com/v1beta/decisions`)
- **Date:** 2026-12-19
- **Mode:** Unpacked single-sentence evaluation (zero cross-sentence packing contamination)
- **Evaluation sets:** EN, FR, NL, PT, SV (strictly commercial-safe subsets; zero CC BY-NC / CC BY-NC-SA sentences)

## 1. Datasets & Commercial-License Filtering

| Lang   | Corpus      | Licence                                                                 | Sent | w/ MWE | Multi-token MWEs | Cont / Disc | Mode 2 Taps |
| ------ | ----------- | ----------------------------------------------------------------------- | ---: | -----: | ---------------: | ----------: | ----------: |
| **en** | PARSEME 1.1 | CC BY 4.0 (VMWEs) / CC BY-SA 3.0 & 4.0 (UD Original/LinES/PUD)          |  100 |     13 |               16 |      5 / 11 |   31+ / 50- |
| **fr** | PARSEME 2.0 | CC BY 4.0 (MWEs) / LGPL-LR (Sequoia) & CC BY (SELEXINI); fr-ud excluded |  100 |     65 |              169 |    132 / 37 |   50+ / 50- |
| **nl** | PARSEME 2.0 | CC BY 4.0 (MWEs) / CC BY-SA 4.0 (UD_Dutch-Alpino)                       |   99 |     54 |               80 |     36 / 44 |   50+ / 50- |
| **pt** | PARSEME 2.0 | CC BY 4.0 (MWEs; PARSEME 2.0 PT)                                        |  100 |     27 |               34 |      31 / 3 |   50+ / 50- |
| **sv** | PARSEME 2.0 | CC BY 4.0 (MWEs) / CC BY-SA 4.0 (Talbanken/PUD)                         |  100 |     28 |               34 |      28 / 6 |   50+ / 50- |

> **Excluded — ES (PARSEME 1.1):** Sentence headers (es-train-_, ES_train1.0-autoconvert-_) do not unambiguously distinguish UD (CC BY-NC-SA 3.0 US) from IXA (CC BY 4.0) in PARSEME 1.1/ES .cupt files.

> **Excluded — DE, IT, PL, UK:** Non-commercial corpora per #967. **FR 2.0:** verified 0 `fr-ud` (CC BY-NC-SA 4.0) sentences present; all 3,730 source sentences are Sequoia (`LGPL-LR`, 3,099) or SELEXINI (`CC BY`, 631).

## 2. Critical Finding: Multi-Sentence Packing Fails on Positive MWEs

Before running the full benchmark, we tested packing 10 sentences into one Decisions API trunk (to reduce request count) vs calling one sentence per request on the same 5 English taps (`results/probe_en.json`).

| Tap | Form           | Gold MWE? | Single `in_mwe` | Packed `in_mwe` |       `Δ` | Max `with_j` `Δ` | Single Latency |
| --: | -------------- | --------- | --------------: | --------------: | --------: | ---------------: | -------------: |
|   0 | `after`        | yes       |           0.963 |           0.543 | **0.420** |            0.026 |         401 ms |
|   1 | `worked`       | yes       |           0.983 |           0.080 | **0.903** |            0.867 |         306 ms |
|   2 | `looking`      | yes       |           0.988 |           0.688 | **0.300** |            0.112 |         263 ms |
|   4 | `successfully` | no        |           0.011 |           0.012 | **0.001** |            0.010 |         295 ms |
|   5 | `of`           | no        |           0.010 |           0.004 | **0.006** |            0.015 |         354 ms |

Overall MAE looked harmless (**0.0389** across 74 probabilities) because ~90% of questions are negative non-MWE words where both modes output ~`0.01`. On the **3 positive taps**, packing dropped `in_mwe` by **0.30–0.90** (`"worked out"`: `0.983 → 0.080`). We therefore ran the **entire 5-language benchmark unpacked (1 sentence per call)**.

## 3. Mode 1: Full-Sentence Two-Pass Extraction (Exact Match)

Pass 1 asks 1 `noul` per non-punct token (_is it in a multi-word fixed expression?_). Tokens with `p ≥ 0.25` enter Pass 2, which asks 1 `noul` per pair (_same expression?_). Connected components of size ≥2 form predicted MWEs.

| Lang   | Best `pair_only` F1 (P / R @t) | Best `joint` F1 (P / R @t)   | `joint+bridge` F1 | Cont / Disc R (`joint`) | Partial-Span Rate (`joint`) | Claude #967 F1 | MTLB-STRUCT #967 F1 |
| ------ | ------------------------------ | ---------------------------- | ----------------: | ----------------------- | --------------------------: | -------------- | ------------------: |
| **en** | 20.7 (23.1 / 18.8 @0.70)       | **21.1** (66.7 / 12.5 @0.95) |              21.1 | 40.0% / 0.0%            |                        0.0% | —              |                   — |
| **fr** | 43.0 (59.4 / 33.7 @0.40)       | **43.8** (64.4 / 33.1 @0.40) |              43.8 | 41.7% / 2.7%            |                       24.1% | 61 (67/56)     |                  62 |
| **nl** | 54.5 (61.9 / 48.8 @0.50)       | **54.5** (69.2 / 45.0 @0.50) |              51.5 | 61.1% / 31.8%           |                       13.5% | 70 (75/66)     |                  24 |
| **pt** | 30.8 (44.4 / 23.5 @0.95)       | **31.6** (39.1 / 26.5 @0.85) |              30.8 | 25.8% / 33.3%           |                       13.0% | —              |                  38 |
| **sv** | 60.8 (53.3 / 70.6 @0.80)       | **58.8** (58.8 / 58.8 @0.80) |              55.9 | 53.6% / 83.3%           |                        5.9% | 65 (53/86)     |                  63 |

> Note: Claude Opus 5.5 (#967) and MTLB-STRUCT (PARSEME 2.0) ran on different sentence samples, so those columns are context rather than paired comparisons. EN uses PARSEME 1.1 (verbal MWEs only, 16 gold items).

### Mode 1 Relaxed vs Exact at Best `joint` Threshold

| Lang   |  `t` | Pred / Gold | Exact TP |            Partial | Exact F1 | Relaxed F1 | Token P / R   |
| ------ | ---: | ----------: | -------: | -----------------: | -------: | ---------: | ------------- |
| **en** | 0.95 |      3 / 16 |        2 |   0 (sub=0, sup=0) |     21.1 |       21.1 | 66.7% / 12.9% |
| **fr** | 0.40 |    87 / 169 |       56 | 21 (sub=3, sup=15) |     43.8 |       60.2 | 82.2% / 51.4% |
| **nl** | 0.50 |     52 / 80 |       36 |   7 (sub=2, sup=5) |     54.5 |       65.2 | 78.3% / 58.7% |
| **pt** | 0.85 |     23 / 34 |        9 |   3 (sub=2, sup=0) |     31.6 |       42.1 | 51.9% / 34.6% |
| **sv** | 0.80 |     34 / 34 |       20 |   2 (sub=1, sup=1) |     58.8 |       64.7 | 63.9% / 68.8% |

## 4. Mode 2: Per-Tap Single-Pass (Quick Peek / Lookup Simulation)

Target from #967: **≥95% of phrase highlights are right in every language**. For each language we show the baseline threshold sweep (`in_mwe >= t` AND `w_j >= t`), plus the highest-recall operating point hitting ≥95% exact or relaxed precision.

### Operating Point Summary (Does It Hit ≥95% Precision?)

| Lang   | Best ≥95% **Exact** P (R @t, pred) | Best ≥95% **Relaxed** P (R @t, pred) | @0.80 Exact P / Relaxed P / Exact R / Neg FPR | Split+Bridge @0.85/0.75 Exact P / Relaxed P / Exact R |
| ------ | ---------------------------------- | ------------------------------------ | --------------------------------------------- | ----------------------------------------------------- |
| **en** | 100.0% (R=12.9% @0.95, n=4)        | 100.0% (R=12.9% @0.95, n=4)          | 87.5% / 87.5% / 22.6% / 2.0%                  | 85.7% / 85.7% / 19.4%                                 |
| **fr** | not hit (n≥3)                      | 96.4% (R=54.0% @0.80, n=28)          | 71.4% / 96.4% / 40.0% / 2.0%                  | 69.6% / 95.7% / 32.0%                                 |
| **nl** | not hit (n≥3)                      | 96.6% (R=56.0% @0.80, n=29)          | 89.7% / 96.6% / 52.0% / 2.0%                  | 89.3% / 96.4% / 50.0%                                 |
| **pt** | not hit (n≥3)                      | 96.6% (R=56.0% @0.70, n=29)          | 74.1% / 100.0% / 40.0% / 0.0%                 | 74.1% / 100.0% / 40.0%                                |
| **sv** | not hit (n≥3)                      | 95.2% (R=80.0% @0.80, n=42)          | 78.6% / 95.2% / 66.0% / 4.0%                  | 84.2% / 97.4% / 64.0%                                 |

#### EN — Mode 2 Threshold Sweep (baseline)

|  `t` | Pred | Exact | Partial | F-Pos | F-Neg | Exact P | Relaxed P | Exact R | Relaxed R | Neg FPR |
| ---: | ---: | ----: | ------: | ----: | ----: | ------: | --------: | ------: | --------: | ------: |
| 0.50 |   12 |    11 |       0 |     0 |     1 |   91.7% |     91.7% |   35.5% |     35.5% |    2.0% |
| 0.60 |   10 |     9 |       0 |     0 |     1 |   90.0% |     90.0% |   29.0% |     29.0% |    2.0% |
| 0.70 |    9 |     8 |       0 |     0 |     1 |   88.9% |     88.9% |   25.8% |     25.8% |    2.0% |
| 0.80 |    8 |     7 |       0 |     0 |     1 |   87.5% |     87.5% |   22.6% |     22.6% |    2.0% |
| 0.85 |    7 |     6 |       0 |     0 |     1 |   85.7% |     85.7% |   19.4% |     19.4% |    2.0% |
| 0.90 |    7 |     6 |       0 |     0 |     1 |   85.7% |     85.7% |   19.4% |     19.4% |    2.0% |
| 0.95 |    4 |     4 |       0 |     0 |     0 |  100.0% |    100.0% |   12.9% |     12.9% |    0.0% |

#### FR — Mode 2 Threshold Sweep (baseline)

|  `t` | Pred | Exact | Partial | F-Pos | F-Neg | Exact P | Relaxed P | Exact R | Relaxed R | Neg FPR |
| ---: | ---: | ----: | ------: | ----: | ----: | ------: | --------: | ------: | --------: | ------: |
| 0.50 |   38 |    24 |       7 |     0 |     7 |   63.2% |     81.6% |   48.0% |     62.0% |   14.0% |
| 0.60 |   37 |    23 |       8 |     0 |     6 |   62.2% |     83.8% |   46.0% |     62.0% |   12.0% |
| 0.70 |   32 |    21 |       8 |     0 |     3 |   65.6% |     90.6% |   42.0% |     58.0% |    6.0% |
| 0.80 |   28 |    20 |       7 |     0 |     1 |   71.4% |     96.4% |   40.0% |     54.0% |    2.0% |
| 0.85 |   23 |    17 |       5 |     0 |     1 |   73.9% |     95.7% |   34.0% |     44.0% |    2.0% |
| 0.90 |   20 |    16 |       3 |     0 |     1 |   80.0% |     95.0% |   32.0% |     38.0% |    2.0% |
| 0.95 |   15 |    12 |       2 |     1 |     0 |   80.0% |     93.3% |   24.0% |     28.0% |    0.0% |

#### NL — Mode 2 Threshold Sweep (baseline)

|  `t` | Pred | Exact | Partial | F-Pos | F-Neg | Exact P | Relaxed P | Exact R | Relaxed R | Neg FPR |
| ---: | ---: | ----: | ------: | ----: | ----: | ------: | --------: | ------: | --------: | ------: |
| 0.50 |   44 |    32 |       8 |     1 |     3 |   72.7% |     90.9% |   64.0% |     80.0% |    6.0% |
| 0.60 |   42 |    32 |       6 |     1 |     3 |   76.2% |     90.5% |   64.0% |     76.0% |    6.0% |
| 0.70 |   38 |    32 |       3 |     1 |     2 |   84.2% |     92.1% |   64.0% |     70.0% |    4.0% |
| 0.80 |   29 |    26 |       2 |     0 |     1 |   89.7% |     96.6% |   52.0% |     56.0% |    2.0% |
| 0.85 |   27 |    22 |       4 |     0 |     1 |   81.5% |     96.3% |   44.0% |     52.0% |    2.0% |
| 0.90 |   24 |    21 |       2 |     0 |     1 |   87.5% |     95.8% |   42.0% |     46.0% |    2.0% |
| 0.95 |   19 |    16 |       2 |     0 |     1 |   84.2% |     94.7% |   32.0% |     36.0% |    2.0% |

#### PT — Mode 2 Threshold Sweep (baseline)

|  `t` | Pred | Exact | Partial | F-Pos | F-Neg | Exact P | Relaxed P | Exact R | Relaxed R | Neg FPR |
| ---: | ---: | ----: | ------: | ----: | ----: | ------: | --------: | ------: | --------: | ------: |
| 0.50 |   35 |    25 |       7 |     0 |     3 |   71.4% |     91.4% |   50.0% |     64.0% |    6.0% |
| 0.60 |   33 |    22 |       8 |     0 |     3 |   66.7% |     90.9% |   44.0% |     60.0% |    6.0% |
| 0.70 |   29 |    21 |       7 |     0 |     1 |   72.4% |     96.6% |   42.0% |     56.0% |    2.0% |
| 0.80 |   27 |    20 |       7 |     0 |     0 |   74.1% |    100.0% |   40.0% |     54.0% |    0.0% |
| 0.85 |   27 |    20 |       7 |     0 |     0 |   74.1% |    100.0% |   40.0% |     54.0% |    0.0% |
| 0.90 |   26 |    19 |       7 |     0 |     0 |   73.1% |    100.0% |   38.0% |     52.0% |    0.0% |
| 0.95 |   17 |    15 |       2 |     0 |     0 |   88.2% |    100.0% |   30.0% |     34.0% |    0.0% |

#### SV — Mode 2 Threshold Sweep (baseline)

|  `t` | Pred | Exact | Partial | F-Pos | F-Neg | Exact P | Relaxed P | Exact R | Relaxed R | Neg FPR |
| ---: | ---: | ----: | ------: | ----: | ----: | ------: | --------: | ------: | --------: | ------: |
| 0.50 |   51 |    40 |       7 |     0 |     4 |   78.4% |     92.2% |   80.0% |     94.0% |    8.0% |
| 0.60 |   47 |    37 |       7 |     0 |     3 |   78.7% |     93.6% |   74.0% |     88.0% |    6.0% |
| 0.70 |   46 |    36 |       7 |     0 |     3 |   78.3% |     93.5% |   72.0% |     86.0% |    6.0% |
| 0.80 |   42 |    33 |       7 |     0 |     2 |   78.6% |     95.2% |   66.0% |     80.0% |    4.0% |
| 0.85 |   37 |    33 |       3 |     0 |     1 |   89.2% |     97.3% |   66.0% |     72.0% |    2.0% |
| 0.90 |   34 |    32 |       2 |     0 |     0 |   94.1% |    100.0% |   64.0% |     68.0% |    0.0% |
| 0.95 |   29 |    27 |       2 |     0 |     0 |   93.1% |    100.0% |   54.0% |     58.0% |    0.0% |

### Effect of Bridging & Split Threshold (`in_mwe >= t`, `w_j >= t - 0.10`, bridge delta 0.25)

| Lang   | `t=0.80` Base (Ex / Part / R) | `t=0.80` Bridge (Ex / Part / R) | `t=0.80` Split+Br (Ex / Part / R) |
| ------ | ----------------------------- | ------------------------------- | --------------------------------- |
| **en** | 7 / 0 / 22.6% (P=87.5%)       | 7 / 0 / 22.6% (P=87.5%)         | 7 / 0 / 22.6% (P=87.5%)           |
| **fr** | 20 / 7 / 40.0% (P=71.4%)      | 20 / 7 / 40.0% (P=71.4%)        | 19 / 8 / 38.0% (P=67.9%)          |
| **nl** | 26 / 2 / 52.0% (P=89.7%)      | 26 / 2 / 52.0% (P=89.7%)        | 27 / 2 / 54.0% (P=90.0%)          |
| **pt** | 20 / 7 / 40.0% (P=74.1%)      | 20 / 7 / 40.0% (P=74.1%)        | 20 / 7 / 40.0% (P=74.1%)          |
| **sv** | 33 / 7 / 66.0% (P=78.6%)      | 33 / 7 / 66.0% (P=78.6%)        | 33 / 7 / 66.0% (P=78.6%)          |

## 5. Latency, Token Usage & Cost (`$0.10 / 1M` input tokens, `$0` output)

| Lang   | Calls (live/cache) | M1 Tokens (avg/sent) | M2 Tokens (avg/tap) | Total USD | M1 p50 / p95 ms | M2 p50 / p95 ms |
| ------ | ------------------ | -------------------: | ------------------: | --------: | --------------- | --------------- |
| **en** | 195 / 11           |       165,509 (1655) |      137,348 (1696) |   $0.0303 | 341 / 522       | 356 / 458       |
| **fr** | 266 / 0            |       289,980 (2900) |      176,420 (1764) |   $0.0466 | 372 / 555       | 347 / 504       |
| **nl** | 246 / 9            |       160,467 (1621) |      139,539 (1395) |   $0.0300 | 350 / 495       | 369 / 502       |
| **pt** | 253 / 0            |       199,307 (1993) |      164,775 (1648) |   $0.0364 | 366 / 493       | 401 / 544       |
| **sv** | 251 / 0            |       175,363 (1754) |      149,405 (1494) |   $0.0325 | 399 / 507       | 408 / 534       |

- **Total benchmark spend:** **1,758,113 input tokens = $0.1758**
- **Projected live per-tap cost:** avg 1599 input tok/tap → **$0.160 per 1,000 taps**
- **Projected offline book pre-computation (3,000 sentences, ~300 pages):** avg 1984 input tok/sent → **$0.60 per book**

## 6. Concrete Error Examples (Across All 5 Languages)

Auto-extracted from Mode 1 (`joint` at each language's best F1 threshold) and Mode 2 (`t=0.50`) so every claim can be audited directly against the source sentences.

### A. Mode 1 False Positives (unannotated in PARSEME — mix of model errors & guideline mismatches)

- **EN** (@0.95): predicted `"grown up"` in: _"We've grown up."_
- **FR** (@0.40): predicted `"champ application"` in: _"Son animateur (souvent dénommé "commissaire" ou "commissaire enquêteur"), ou son groupe d'animateurs (souvent dénommé "commission d'enquête"), est réputé d'une part indépendant des autorités concernées, organisatrice et décisionnaire, et du champ d'application de l'enquête publique, et d'autre part sans conflit d'intérêts."_
- **FR** (@0.40): predicted `"usage unique"` in: _"à usage unique seulement."_
- **NL** (@0.50): predicted `"zocht contact met"` in: _"Ze zocht contact met ploegleider Zijlaard die adviseerde te gokken op de sprint."_
- **NL** (@0.50): predicted `"Met knipoog"` in: _"Met een knipoog naar het gravel:,,Dat hoort natuurlijk eigenlijk niet, een Zuid-Amerikaan zover op gras''"_
- **PT** (@0.85): predicted `"Por último"` in: _"Por último, uma dose de maisena."_
- **PT** (@0.85): predicted `"o ponto de vista"` in: _"Ser conservador, do ponto de vista penal, é favorecer o aprisionamento massivo em detrimento de normas criadas com alternativas a ele."_
- **SV** (@0.80): predicted `"Var fjärde"` in: _"- Var fjärde läkare har under de senaste fyra åren slutat röka, kommenterar dr Horn."_
- **SV** (@0.80): predicted `"uppgår till"` in: _"Statligt taxerad inkomst uppgår till 40000 kr."_

### B. Mode 1 Partial / Boundary Mismatches (isolated-branch drops or extra articles)

- **FR** (`VID`): predicted `"a trait à"` vs gold `"a trait"` in: _"Madame la Présidente, j'interviendrai contre, en effet, pour une raison de principe qui me paraît tout à fait essentielle et qui a trait au respect des Traités, et notamment de l'article 7 du traité d'Amsterdam."_
- **FR** (`AdpID`): predicted `"à nom de"` vs gold `"à le nom de"` in: _"On découvre des fiches de paie au nom de Xavière Tiberi, émanant du conseil général de l'Essonne."_
- **NL** (`IAV`, disc): predicted `"op lag wachten"` vs gold `"op wachten"` in: _"In nog geen dertig seconden verspeelde springruiter Wout-Jan van der Schans gistermiddag de Europese titel die lonkend op hem lag te wachten."_
- **NL** (`VID`, disc): predicted `"te werk te gaan"` vs gold `"te werk gaan"` in: _"Ik besloot serieuzer te werk te gaan."_
- **PT** (`NID`): predicted `"papo furado"` vs gold `"o papo furado"` in: _"Considere o papel do papo furado em áreas altamente complexas, como a saúde."_
- **PT** (`AdpID`): predicted `"o que"` vs gold `"a o passo que"` in: _"Em 2016, foram empenhados no fundo aproximadamente R$ 41 milhões, ao passo que o programa por renúncia fiscal captou cerca de R$ 1,14 bilhão."_
- **SV** (`LVC.full`): predicted `"anspråk på"` vs gold `"göra anspråk"` in: _"Mot detta invänds, att även om gruppäktenskap skulle lösa vissa problem, skulle andra problem skapas, då inte längre en man och en kvinna kunde göra anspråk på att få rå om varandra."_
- **SV** (`IRV`): predicted `"vänder sig till"` vs gold `"vänder sig"` in: _"Man vänder sig till barnavårdsnämnden."_

### C. Mode 1 Missed Gold MWEs (with Pass-1 token probabilities)

- **EN** (`VPC.full`): missed `"worked out"` [p1: worked:0.66, out:0.68] in: _"Many aspects of the transition have already been successfully debated and worked out, for example continuity in Kong's civil service."_
- **EN** (`LVC.full`, disc): missed `"made comments"` [p1: made:0.60, comments:0.37] in: _""Further, I find it even more disturbing that he made these comments about a nation that just last year tested nuclear weapons -- shortly after voicing his public opposition to the Comprehensive Test Ban Treaty."_
- **FR** (`AdvID`, disc): missed `"pour raison"` [p1: pour:0.01, raison:0.04] in: _"Madame la Présidente, j'interviendrai contre, en effet, pour une raison de principe qui me paraît tout à fait essentielle et qui a trait au respect des Traités, et notamment de l'article 7 du traité d'Amsterdam."_
- **FR** (`AdjID`): missed `"de principe"` [p1: de:0.03, principe:0.04] in: _"Madame la Présidente, j'interviendrai contre, en effet, pour une raison de principe qui me paraît tout à fait essentielle et qui a trait au respect des Traités, et notamment de l'article 7 du traité d'Amsterdam."_
- **NL** (`VID`, disc): missed `"zich populair gemaakt"` [p1: zich:0.15, populair:0.16, gemaakt:0.22] in: _"Oranje, topscorer in het kaarten-klassement, had zich tijdens het toernooi niet populair gemaakt."_
- **NL** (`IAV`): missed `"gokken op"` [p1: gokken:0.34, op:0.20] in: _"Ze zocht contact met ploegleider Zijlaard die adviseerde te gokken op de sprint."_
- **PT** (`IRV`): missed `"se viu"` [p1: se:0.30, viu:0.21] in: _"O Planalto se viu acusado de liberar para destruição uma área preservada de floresta amazônica do tamanho do Espírito Santo."_
- **PT** (`IRV`): missed `"se mudou"` [p1: se:0.26, mudou:0.22] in: _"Desde quando se mudou para a cidade, aos 17, Serjão se tornou uma celebridade local."_
- **SV** (`LVC.full`): missed `"resmöjligheter har"` [p1: resmöjligheter:0.00, har:0.00] in: _"Vilka resmöjligheter har du när du skall till och från jobbet / skolan?"_
- **SV** (`IRV`): missed `"känner dig"` [p1: känner:0.43, dig:0.32] in: _"Du själv är kanske stor och stark och känner dig säker på dig själv."_
