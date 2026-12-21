# Stage 1 Pre-Extracted Construct Index Benchmark (Wiktionary + Closed Rules)

Zero API cost, zero neural model. Evaluates how much of PARSEME's gold multi-token MWEs a compact on-device **Stage 1 candidate proposer** (Kaikki Wiktionary + closed-class particle/reflexive/LVC rules) already recalls, how many candidates per sentence/tap pass to a Stage 2 verifier, and exact compressed asset sizes.

## 1. Extracted Wiktionary Lexicon Sizes (On-Device Footprint)

| Lang   | Total Entries | MWEs (2–6 words) | Verbal MWEs | Idiomatic Tag | Separable Pairs | Scoped Forms | Verb Forms |   Core (gz) | Full w/ Lemmas (gz) |
| ------ | ------------: | ---------------: | ----------: | ------------: | --------------: | -----------: | ---------: | ----------: | ------------------: |
| **nl** |       146,790 |            9,656 |       6,842 |           649 |           8,464 |       11,992 |     68,022 |   **68 KB** |          **541 KB** |
| **sv** |       313,822 |            7,926 |       4,098 |           721 |           1,875 |       14,610 |     65,504 |   **50 KB** |          **521 KB** |
| **fr** |       404,127 |           20,769 |       3,610 |           237 |               0 |       28,940 |    288,888 |  **157 KB** |         **2359 KB** |
| **pt** |       447,028 |           11,216 |         980 |         1,132 |               0 |       22,820 |    325,650 |   **79 KB** |         **2687 KB** |
| **en** |     1,499,161 |          274,994 |      50,139 |         8,200 |          17,527 |       47,960 |    179,709 | **1817 KB** |         **3636 KB** |

- **5-language total:** 2.12 MB core / 9.52 MB full (gzipped JSON; binary FST/DAWG shrinks further).
- **Projected 12-language total:** ~5.1 MB core / ~22.8 MB full with scoped inflection tables.

## 2. Recall, Raw Precision & Candidate Load (Decision-2 100-Sent Benchmark Sets)

- **A:** Wiktionary contiguous surface/scoped-lemma match
- **B:** A + Wiktionary discontinuous lemma match (gap ≤8) + separable verb pairs
- **C:** B + closed-class reflexive clitics & verb particles
- **C+:** C + closed-class verb+preposition (IAV) & common light-verb+noun (LVC)

### NL (PARSEME 2.0 all-MWE, 80 gold MWEs: 36 cont / 44 disc)

| Config          |   Exact R | Relaxed R | Cont R / Disc R | Raw Exact P | Raw Relaxed P | Avg Cands/Sent (p95) | Taps w/ 0 Cands | Avg Cands/Tap |  Time |
| --------------- | --------: | --------: | --------------- | ----------: | ------------: | -------------------: | --------------: | ------------: | ----: |
| A (cont)        |  **2.5%** |      3.8% | 5.6% / 0.0%     |       11.8% |         17.6% |              0.2 (1) |           93.0% |          0.07 |  6 ms |
| B (+disc/sep)   | **17.5%** |     30.0% | 5.6% / 27.3%    |        9.4% |         14.8% |              1.5 (7) |           70.0% |          0.43 | 12 ms |
| C (+refl/part)  | **28.7%** |     47.5% | 22.2% / 34.1%   |        5.6% |          9.2% |             4.2 (13) |           53.0% |          0.96 | 17 ms |
| C+ (+IAV/LVC)   | **36.3%** |     57.5% | 33.3% / 38.6%   |        4.9% |          7.9% |             6.0 (20) |           33.0% |          1.40 | 12 ms |
| C (gold lemma)  | **26.3%** |     36.3% | 16.7% / 34.1%   |        9.8% |         12.6% |              2.2 (8) |           63.0% |          0.56 |  6 ms |
| C+ (gold lemma) | **33.8%** |     46.3% | 25.0% / 40.9%   |        8.9% |         11.6% |             3.1 (10) |           54.0% |          0.82 |  8 ms |

### SV (PARSEME 2.0 all-MWE, 34 gold MWEs: 28 cont / 6 disc)

| Config          |   Exact R | Relaxed R | Cont R / Disc R | Raw Exact P | Raw Relaxed P | Avg Cands/Sent (p95) | Taps w/ 0 Cands | Avg Cands/Tap |  Time |
| --------------- | --------: | --------: | --------------- | ----------: | ------------: | -------------------: | --------------: | ------------: | ----: |
| A (cont)        | **35.3%** |     38.2% | 42.9% / 0.0%    |       21.1% |         24.6% |              0.6 (2) |           75.0% |          0.27 |  4 ms |
| B (+disc/sep)   | **44.1%** |     50.0% | 42.9% / 50.0%   |        6.6% |          8.0% |             2.3 (10) |           59.0% |          0.68 | 17 ms |
| C (+refl/part)  | **64.7%** |     73.5% | 67.9% / 50.0%   |        3.6% |          4.9% |             6.1 (20) |           44.0% |          1.47 | 11 ms |
| C+ (+IAV/LVC)   | **76.5%** |     85.3% | 78.6% / 66.7%   |        3.4% |          4.4% |             7.7 (23) |           34.0% |          1.73 |  8 ms |
| C (gold lemma)  | **64.7%** |     70.6% | 67.9% / 50.0%   |        6.2% |          7.9% |             3.5 (10) |           50.0% |          0.93 |  4 ms |
| C+ (gold lemma) | **76.5%** |     82.4% | 78.6% / 66.7%   |        5.8% |          7.1% |             4.5 (15) |           40.0% |          1.15 |  4 ms |

### FR (PARSEME 2.0 all-MWE, 169 gold MWEs: 132 cont / 37 disc)

| Config          |   Exact R | Relaxed R | Cont R / Disc R | Raw Exact P | Raw Relaxed P | Avg Cands/Sent (p95) | Taps w/ 0 Cands | Avg Cands/Tap |  Time |
| --------------- | --------: | --------: | --------------- | ----------: | ------------: | -------------------: | --------------: | ------------: | ----: |
| A (cont)        | **32.5%** |     43.8% | 41.7% / 0.0%    |       25.2% |         37.2% |              2.2 (7) |           66.0% |          0.39 |  8 ms |
| B (+disc/sep)   | **34.9%** |     46.7% | 41.7% / 10.8%   |        9.5% |         17.2% |             6.2 (21) |           56.0% |          0.90 | 26 ms |
| C (+refl/part)  | **40.2%** |     53.3% | 47.0% / 16.2%   |       10.1% |         17.3% |             6.7 (21) |           46.0% |          1.02 | 23 ms |
| C+ (+IAV/LVC)   | **42.6%** |     59.2% | 47.7% / 24.3%   |        5.4% |         10.7% |            13.4 (31) |           21.0% |          1.84 | 23 ms |
| C (gold lemma)  | **42.0%** |     55.0% | 49.2% / 16.2%   |        9.9% |         17.2% |             7.2 (21) |           43.0% |          0.96 | 21 ms |
| C+ (gold lemma) | **46.2%** |     60.9% | 50.0% / 32.4%   |        6.5% |         12.1% |            12.0 (29) |           24.0% |          1.53 | 22 ms |

### PT (PARSEME 2.0 all-MWE, 34 gold MWEs: 31 cont / 3 disc)

| Config          |   Exact R | Relaxed R | Cont R / Disc R | Raw Exact P | Raw Relaxed P | Avg Cands/Sent (p95) | Taps w/ 0 Cands | Avg Cands/Tap |  Time |
| --------------- | --------: | --------: | --------------- | ----------: | ------------: | -------------------: | --------------: | ------------: | ----: |
| A (cont)        | **41.2%** |     50.0% | 45.2% / 0.0%    |       20.0% |         25.7% |              0.7 (2) |           76.0% |          0.26 |  4 ms |
| B (+disc/sep)   | **41.2%** |     55.9% | 45.2% / 0.0%    |        6.6% |         13.3% |              2.1 (8) |           66.0% |          0.53 | 12 ms |
| C (+refl/part)  | **64.7%** |     79.4% | 71.0% / 0.0%    |        8.3% |         13.6% |              2.6 (9) |           52.0% |          0.77 | 11 ms |
| C+ (+IAV/LVC)   | **76.5%** |     94.1% | 77.4% / 66.7%   |        2.8% |          4.8% |             9.4 (20) |           27.0% |          1.66 | 10 ms |
| C (gold lemma)  | **64.7%** |     79.4% | 71.0% / 0.0%    |        8.2% |         13.5% |              2.7 (9) |           52.0% |          0.69 | 10 ms |
| C+ (gold lemma) | **76.5%** |     91.2% | 77.4% / 66.7%   |        4.3% |          6.8% |             6.0 (15) |           36.0% |          1.18 | 10 ms |

### EN (PARSEME 1.1 verbal-only, 16 gold MWEs: 5 cont / 11 disc)

| Config          |   Exact R | Relaxed R | Cont R / Disc R | Raw Exact P | Raw Relaxed P | Avg Cands/Sent (p95) | Taps w/ 0 Cands | Avg Cands/Tap |  Time |
| --------------- | --------: | --------: | --------------- | ----------: | ------------: | -------------------: | --------------: | ------------: | ----: |
| A (cont)        | **31.3%** |     31.3% | 100.0% / 0.0%   |        9.6% |          9.6% |              0.5 (2) |           82.7% |          0.17 |  7 ms |
| B (+disc/sep)   | **37.5%** |     43.8% | 100.0% / 9.1%   |        2.1% |          2.4% |             2.9 (10) |           70.4% |          0.56 | 13 ms |
| C (+refl/part)  | **37.5%** |     43.8% | 100.0% / 9.1%   |        0.4% |          0.5% |            14.2 (38) |           43.2% |          1.86 | 14 ms |
| C+ (+IAV/LVC)   | **50.0%** |     56.3% | 100.0% / 27.3%  |        0.5% |          0.6% |            16.2 (41) |           27.2% |          2.26 | 16 ms |
| C (gold lemma)  | **37.5%** |     43.8% | 100.0% / 9.1%   |        1.1% |          1.3% |             5.5 (16) |           56.8% |          1.05 | 11 ms |
| C+ (gold lemma) | **62.5%** |     62.5% | 100.0% / 45.5%  |        1.5% |          1.6% |             6.9 (20) |           45.7% |          1.38 | 12 ms |

## 3. Full Clean Dev/Test Split Verification (Larger Sample)

| Lang   | Sentences | Gold MWEs | Config C Exact R / Relaxed R (cands/s) | Config C+ Exact R / Relaxed R (cands/s) | C+ Gold-Lemma Exact R / Relaxed R |        Speed |
| ------ | --------: | --------: | -------------------------------------- | --------------------------------------- | --------------------------------- | -----------: |
| **nl** |        10 |         6 | 50.0% / 66.7% (2.4)                    | 50.0% / 83.3% (4.7)                     | **33.3%** / **50.0%**             | 0.10 ms/sent |
| **sv** |       463 |       201 | 54.7% / 64.2% (7.4)                    | 71.6% / 81.6% (9.2)                     | **73.1%** / **81.1%**             | 0.14 ms/sent |
| **fr** |       353 |       503 | 40.6% / 51.7% (6.3)                    | 43.3% / 59.0% (12.5)                    | **45.3%** / **58.3%**             | 0.20 ms/sent |
| **pt** |        46 |        11 | 45.5% / 72.7% (2.2)                    | 63.6% / 90.9% (8.4)                     | **63.6%** / **90.9%**             | 0.09 ms/sent |
| **en** |      3677 |       495 | 54.5% / 63.4% (14.0)                   | 61.0% / 70.3% (15.8)                    | **78.8%** / **86.5%**             | 0.13 ms/sent |

## 4. Tier-1 Zero-ML Precision Check (Wiktionary Contiguous Hits Alone, Full Clean Split)

Can ANY subset of Wiktionary contiguous matches ship without a Stage 2 verifier (≥95% precision)?

| Lang   | All Contiguous (P / RelP, n) | Non-Verbal Contiguous (P / RelP, n) | 3+ Words Contiguous (P / RelP, n) | Idiom-Tagged (P / RelP, n) |
| ------ | ---------------------------- | ----------------------------------- | --------------------------------- | -------------------------- |
| **nl** | 100.0% / 100.0% (n=1)        | —                                   | —                                 | —                          |
| **sv** | 21.5% / 25.5% (n=326)        | 14.3% / 17.9% (n=252)               | 80.0% / 84.0% (n=25)              | 20.0% / 20.0% (n=10)       |
| **fr** | 24.0% / 36.8% (n=712)        | 22.3% / 34.0% (n=677)               | 65.7% / 87.3% (n=134)             | 100.0% / 100.0% (n=1)      |
| **pt** | 7.7% / 15.4% (n=26)          | 10.0% / 20.0% (n=20)                | 0.0% / 0.0% (n=2)                 | —                          |
| **en** | 13.0% / 14.8% (n=1741)       | —                                   | 8.8% / 19.6% (n=148)              | 20.2% / 21.0% (n=238)      |

## 5. Recall by PARSEME Category (Config C vs C+ Gold-Lemma, Full Clean Split)

### NL

| Category    | Gold Count | Config C Exact R | Config C+ (gold lemma) Exact R |
| ----------- | ---------: | ---------------: | -----------------------------: |
| `VID`       |          2 |             0.0% |                           0.0% |
| `AdvID`     |          1 |           100.0% |                           0.0% |
| `DetID`     |          1 |             0.0% |                           0.0% |
| `LVC.cause` |          1 |           100.0% |                         100.0% |
| `IAV`       |          1 |           100.0% |                         100.0% |

### SV

| Category    | Gold Count | Config C Exact R | Config C+ (gold lemma) Exact R |
| ----------- | ---------: | ---------------: | -----------------------------: |
| `AdvID`     |         45 |            51.1% |                          51.1% |
| `LVC.full`  |         40 |             0.0% |                          92.5% |
| `IVPC.full` |         28 |            96.4% |                          96.4% |
| `VID`       |         27 |            40.7% |                          40.7% |
| `IRV`       |         19 |           100.0% |                         100.0% |
| `IVPC.semi` |         17 |           100.0% |                         100.0% |
| `AdpID`     |         10 |            40.0% |                          40.0% |
| `DetID`     |          7 |            57.1% |                          57.1% |
| `PronID`    |          3 |           100.0% |                         100.0% |
| `ConjID`    |          3 |            33.3% |                          33.3% |
| `AdjID`     |          1 |           100.0% |                         100.0% |
| `LVC.cause` |          1 |             0.0% |                           0.0% |

### FR

| Category      | Gold Count | Config C Exact R | Config C+ (gold lemma) Exact R |
| ------------- | ---------: | ---------------: | -----------------------------: |
| `NID`         |        154 |            27.3% |                          27.3% |
| `AdvID`       |        110 |            43.6% |                          44.5% |
| `AdpID`       |         60 |            68.3% |                          73.3% |
| `VID`         |         54 |            40.7% |                          44.4% |
| `LVC.full`    |         44 |             9.1% |                          43.2% |
| `IRV`         |         20 |           100.0% |                         100.0% |
| `DetID`       |         16 |            25.0% |                          25.0% |
| `ConjID`      |         15 |            60.0% |                          80.0% |
| `AdjID`       |         15 |            53.3% |                          53.3% |
| `NV.VID`      |         11 |            45.5% |                          45.5% |
| `PronID`      |          2 |             0.0% |                           0.0% |
| `LVC.cause`   |          1 |             0.0% |                           0.0% |
| `NV.LVC.full` |          1 |           100.0% |                         100.0% |

### PT

| Category    | Gold Count | Config C Exact R | Config C+ (gold lemma) Exact R |
| ----------- | ---------: | ---------------: | -----------------------------: |
| `IRV`       |          3 |           100.0% |                         100.0% |
| `NID`       |          2 |             0.0% |                           0.0% |
| `AdvID`     |          2 |            50.0% |                          50.0% |
| `LVC.full`  |          1 |             0.0% |                         100.0% |
| `IAV`       |          1 |             0.0% |                         100.0% |
| `LVC.cause` |          1 |             0.0% |                           0.0% |
| `AdpID`     |          1 |           100.0% |                         100.0% |

### EN

| Category    | Gold Count | Config C Exact R | Config C+ (gold lemma) Exact R |
| ----------- | ---------: | ---------------: | -----------------------------: |
| `LVC.full`  |        165 |            11.5% |                          76.4% |
| `VPC.full`  |        144 |           100.0% |                         100.0% |
| `VID`       |         76 |            48.7% |                          50.0% |
| `IAV`       |         44 |            93.2% |                          93.2% |
| `LVC.cause` |         36 |             0.0% |                          33.3% |
| `VPC.semi`  |         26 |           100.0% |                         100.0% |
| `MVC`       |          4 |            75.0% |                          75.0% |

## 6. Sample Missed Gold MWEs (Config C on Decision-2 Sets)

### NL

- `VID` (disc, gap=4): **"zich populair gemaakt"** (lemma: `zich populair maken`, inWikDirect=false) — _"Oranje, topscorer in het kaarten-klassement, had zich tijdens het toernooi niet populair gemaakt."_
- `DetID`: **"de meeste"** (lemma: `de veel`, inWikDirect=false) — _"Maar de meeste pijn deed het gedesillusioneerde Oranje zichzelf."_
- `LVC.full` (disc, gap=2): **"had moeite"** (lemma: `hebben moeite`, inWikDirect=false) — _"Tot halverwege de koers had Van Alebeek moeite om zich volledig te concentreren op de wedstrijd."_
- `AdvID`: **"nog geen"** (lemma: `nog geen`, inWikDirect=false) — _"In nog geen dertig seconden verspeelde springruiter Wout-Jan van der Schans gistermiddag de Europese titel die lonkend op hem lag te wachten."_
- `LVC.full` (disc, gap=7): **"namen voorsprong"** (lemma: `nemen voorsprong`, inWikDirect=false) — _"In de 68ste minuut namen de Egyptenaren een luid bejubelde en beslissende voorsprong."_
- `LVC.full` (disc, gap=9): **"boekten zege"** (lemma: `boeken zege`, inWikDirect=false) — _"De Afrikanen boekten in de kwartfinale in Rosario een 2 - 1 zege, de Nederlanders dropen gefrustreerd en beschaamd af."_

### SV

- `LVC.full`: **"resmöjligheter har"** (lemma: `resmöjlighet ha`, inWikDirect=false) — _"Vilka resmöjligheter har du när du skall till och från jobbet / skolan?"_
- `LVC.full`: **"göra anspråk"** (lemma: `göra anspråk`, inWikDirect=false) — _"Mot detta invänds, att även om gruppäktenskap skulle lösa vissa problem, skulle andra problem skapas, då inte längre en man och en kvinna kunde göra anspråk på att få rå om varandra."_
- `AdvID` (disc, gap=1): **"på sikt"** (lemma: `på sikt`, inWikDirect=false) — _"En viktig uppgift för växtförädlingen på längre sikt är att försöka få fram sorter med högre proteinhalt och lämplig aminosyrasammansättning i proteinet, alltså en kvalitetsförädling (jfr del 2, s. 59)."_
- `AdpID`: **"Vid sidan av"** (lemma: `vid sida av`, inWikDirect=false) — _"Vid sidan av dessa åsiktsförändringar har samhällets omstrukturering bidragit till en helt ny inställning till äktenskapet."_
- `AdvID`: **"I övrigt"** (lemma: `i övrig`, inWikDirect=false) — _"I övrigt kommer skolan att på annat sätt informera hemmen om elevernas skolarbete och studieresultat."_
- `LVC.full` (disc, gap=3): **"har undervisningsväsende"** (lemma: `ha undervisningsväsende`, inWikDirect=false) — _"Därför att vi har ett brett förankrat undervisningsväsende."_

### FR

- `AdvID` (disc, gap=1): **"pour raison"** (lemma: `pour raison`, inWikDirect=false) — _"Madame la Présidente, j'interviendrai contre, en effet, pour une raison de principe qui me paraît tout à fait essentielle et qui a trait au respect des Traités, et notamment de l'article 7 du traité d'Amsterdam."_
- `AdjID`: **"de principe"** (lemma: `de principe`, inWikDirect=false) — _"Madame la Présidente, j'interviendrai contre, en effet, pour une raison de principe qui me paraît tout à fait essentielle et qui a trait au respect des Traités, et notamment de l'article 7 du traité d'Amsterdam."_
- `NID`: **"conseil général"** (lemma: `conseil général`, inWikDirect=false) — _"On découvre des fiches de paie au nom de Xavière Tiberi, émanant du conseil général de l'Essonne."_
- `AdvID` (disc, gap=1): **"à tête"** (lemma: `à tête`, inWikDirect=false) — _"On s'en aperçoit aux nombreuses lettres que nous recevons des organisations environnementales mais aussi du secteur économique, avec à sa tête l'industrie du ciment, bien entendu, mais également beaucoup d'autres secteurs, comme l'industrie de transformation du bois, l'industrie du papier, l'industrie de transformation du métal, etc."_
- `DetID`: **"beaucoup d'"** (lemma: `beaucoup de`, inWikDirect=false) — _"On s'en aperçoit aux nombreuses lettres que nous recevons des organisations environnementales mais aussi du secteur économique, avec à sa tête l'industrie du ciment, bien entendu, mais également beaucoup d'autres secteurs, comme l'industrie de transformation du bois, l'industrie du papier, l'industrie de transformation du métal, etc."_
- `AdvID`: **"En peloton"** (lemma: `en peloton`, inWikDirect=false) — _"En peloton ils s’effectuent au rythme d’un départ toutes les 2 à 5 minutes en fonction de la taille du peloton."_

### PT

- `IAV` (disc, gap=1): **"Trata de"** (lemma: `tratar de`, inWikDirect=false) — _"Trata-se de uma reserva mineral criada na década de 1980 para tentar preservar recursos estratégicos para o país."_
- `LVC.full`: **"têm oportunidade"** (lemma: `ter oportunidade`, inWikDirect=false) — _"É no campo que os donos da casa têm oportunidade de mostrar sua superioridade."_
- `LVC.cause`: **"sanções impostas"** (lemma: `sanção impor`, inWikDirect=false) — _"A exigência de redução da equipe diplomática americana foi uma resposta às sanções impostas pelo Congresso americano contra a Rússia por interferência nas eleições presidenciais de 2016."_
- `NID`: **"tratados internacionais"** (lemma: `tratado internacional`, inWikDirect=false) — _"Isso não significa que o juiz pode decidir o que quiser, pois ele tem de seguir a normativa nacional e os tratados internacionais."_
- `LVC.full` (disc, gap=1): **"tem vigor"** (lemma: `ter vigor`, inWikDirect=false) — _"E capricha na solução final, que, embora seja um tanto óbvia, tem algum vigor."_
- `NID`: **"taxa de desemprego"** (lemma: `taxa de desemprego`, inWikDirect=false) — _"A taxa de desemprego no país ficou em 12,8% no trimestre encerrado em julho, divulgou nesta quinta-feira (30) o IBGE."_

### EN

- `LVC.full` (disc, gap=1): **"made comments"** (lemma: `make comment`, inWikDirect=false) — _""Further, I find it even more disturbing that he made these comments about a nation that just last year tested nuclear weapons -- shortly after voicing his public opposition to the Comprehensive Test Ban Treaty."_
- `LVC.full` (disc, gap=3): **"have rights"** (lemma: `have rights`, inWikDirect=false) — _"If he or she did not, then they should have all the same rights as other Iraqis."_
- `LVC.full` (disc, gap=1): **"apply filter"** (lemma: `apply filter`, inWikDirect=false) — _"You can apply a filter to a row or column field to show the top or bottom n items based on a total."_
- `LVC.cause` (disc, gap=5): **"caused deaths"** (lemma: `cause death`, inWikDirect=false) — _"One of the most widespread myths of recent times is that the Chernobyl nuclear reactor accident in 1986 caused many thousands of extra cancer deaths in neighbouring regions, and that public health has been severely affected by exposure to radiation."_
- `LVC.full` (disc, gap=1): **"filter apply"** (lemma: `filter apply`, inWikDirect=false) — _"Each filter you apply is added to the ones you already have in effect."_
- `LVC.cause` (disc, gap=2): **"makes grateful"** (lemma: `make grateful`, inWikDirect=false) — _"The urge to protect and gather them all in is almost overwhelming, and makes me more grateful for the blessings I have."_
