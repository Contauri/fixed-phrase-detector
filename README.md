# Contauri fixed-phrase detector

This repository holds the 12-language on-device fixed-phrase (multiword expression) detector used by Contauri (`en`, `es`, `ca`, `fr`, `de`, `it`, `pt`, `nl`, `pl`, `sv`, `ru`, `uk`).

## Architecture (`v5` modular packs)

`UnifiedMweV4` runs a shared encoder (`jhu-clsp/mmBERT-small`, 12 layers, `SEQ_LEN=64`) split into one base pack and one pack per language. A learner downloads only the base pack and the languages they read.

1. **Shared base pack (`mwe_base`, `29.19 MB` gz).**
   - `mwe_v4_L0_L4_noemb_int8.tflite` (`8.19 MB` raw, `6.86 MB` gz): INT8 layers 0-3 and the `L4` dual head taking pre-embedded `inputs_embeds: [1, 64, 384]`.
   - `mwe_v4_L4_L12_int8.tflite` (`15.79 MB` raw, `13.58 MB` gz): INT8 layers 4-11 and the `L12` dual head.
   - `emb_core.bin` (`EMB4` v1, `2.17 MB` raw, `2.00 MB` gz): shared INT4 blockwise-32 embeddings for `10,357` tokens used in 6 or more languages, tokens `0..999`, and `UNK` (`id=3`).
   - `mwe_bpe.bin` (`MBPE` v2, `11.68 MB` raw, `6.77 MB` gz): memory-mapped binary tokenizer with a 24-byte header and a sorted 16-byte `(left_id, right_id, rank, merged_id)` merge table for binary search without loading merges onto the heap.
   - `base_config.json`: schema v6 sequence limits, `hidden_size = 384`, `L4` early-exit gates (`tau = 2.5`, `ov_max = 0.25`), and `compat_id = 2fa785621aa8c070` (first 16 hex characters of the SHA-256 of `mwe_v4_L0_L4_noemb_int8.tflite` + `emb_core.bin`).
2. **Per-language pack (`mwe_lang_<lang>`, `1.13-6.13 MB` gz each).**
   - `emb.bin` (`EMB4` v1 delta): memory-mapped INT4 blockwise-32 embeddings for tokens absent from `emb_core.bin`. Runtime lookup checks the language delta table first, then `emb_core.bin`, then `UNK`.
   - `stage1.bin` (`MWE1` v1, single language slice): memory-mapped Stage 1 lexicon supporting contiguous tries, English slot templates, separable/particle verbs, reflexive verbs, flexible 2-3 token frames, Slavic allomorphs, Romance enclitic infinitives, and `l'/s'/m'/t'` clitic stripping.
   - `thresholds.json`: schema v6 per-language `s1_th`, `ov_th`, `use_ov` values sourced from [config/thresholds.json](config/thresholds.json), plus matching `compat_id`.

## Per-language pack sizes and Gold metrics (`v5`)

Gold metrics are evaluated at the shipped real-book precision thresholds from [config/thresholds.json](config/thresholds.json). `extraOovPct` measures extra OOV tokens on held-out eval texts relative to the full 64k vocabulary.

| Lang | Archive (`gz`) | Delta `emb.bin` raw (`vocab`) | `stage1.bin` raw | `extraOovPct` | Gold P | Gold R | Gold F1 | `s1_th` | `ov_th` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `en` | `3.35 MB` | `2.62 MB` (`12,482`) | `2.62 MB` | `0.946%` | `0.8313` (`en_teacher`) | `0.5897` | `0.6900` | `1.5` | Off |
| `es` | `3.22 MB` | `2.71 MB` (`12,906`) | `2.39 MB` | `1.066%` | `0.7879` | `0.4815` | `0.5977` | `1.0` | Off |
| `ca` | `1.50 MB` | `1.54 MB` (`7,353`) | `0.26 MB` | `0.889%` | `0.7619` | `0.5161` | `0.6154` | `2.0` | Off |
| `fr` | `6.13 MB` | `3.68 MB` (`17,547`) | `8.67 MB` | `0.268%` | `0.5718` | `0.4129` | `0.4795` | `1.5` | Off |
| `de` | `2.42 MB` | `1.92 MB` (`9,170`) | `2.06 MB` | `1.278%` | `0.8043` | `0.4933` | `0.6116` | `1.0` | Off |
| `it` | `2.07 MB` | `1.79 MB` (`8,522`) | `1.34 MB` | `0.925%` | `0.7576` | `0.5906` | `0.6637` | `1.5` | `3.0` |
| `pt` | `2.55 MB` | `2.28 MB` (`10,879`) | `1.40 MB` | `0.881%` | `0.9079` (`pt_teacher`) | `0.4694` | `0.6188` | `2.5` | Off |
| `nl` | `1.63 MB` | `1.49 MB` (`7,114`) | `0.75 MB` | `1.582%` | `0.8000` (`nl_teacher`) | `0.5000` | `0.6154` | `1.0` | `3.0` |
| `pl` | `1.80 MB` | `1.12 MB` (`5,336`) | `2.65 MB` | `1.859%` | `0.8493` | `0.5905` | `0.6966` | `1.0` | `3.0` |
| `sv` | `1.26 MB` | `1.20 MB` (`5,715`) | `0.46 MB` | `0.503%` | `0.7176` | `0.6131` | `0.6612` | `1.5` | `3.0` |
| `ru` | `2.69 MB` | `1.65 MB` (`7,856`) | `4.52 MB` | `0.478%` | `0.8361` | `0.5484` | `0.6623` | `1.0` | `3.0` |
| `uk` | `1.13 MB` | `1.09 MB` (`5,218`) | `0.48 MB` | `0.372%` | `0.7397` | `0.7826` | `0.7606` | `1.0` | `2.5` |

On the noisy `en` test split (same threshold `1.5`), `v5` scored `P=0.2170`, `R=0.4015`, `F1=0.2817`.

## Verification summary (`v5`)

- **Parity fixture (`36` real-book rows across 12 languages):** `36/36` core+delta `EMB4` matches, `36/36` Stage 1 matches, `36/36` phrase matches, `0` mismatches.
- **Neural execution split:** `31` neural rows and `5` skipped rows (no active Stage 1 hits and `use_ov = false`), `48.4%` `L4` early-exit rate among neural rows.
- **Host CPU latency on neural rows (XNNPACK):** `14.87 ms` p50, `15.38 ms` p95.
- **FP32 to modular LiteRT parity (`304` `dev_gen` candidates):** `pearson_r_12 = 0.9951`, `pearson_r_4 = 0.9974`, `mae_12 = 0.4954`.

Run unit tests and syntax checks:

```sh
python3 -m unittest discover -s tests -v
python3 -m py_compile train/*.py tool/*.py
shellcheck tool/publish-model-pack.sh
```

Verify unpacked modular `v5` release directories without PyTorch:

```sh
python3 tool/verify-release-pack.py \
  --base-dir path/to/base \
  --langs-dir path/to/lang \
  --fixture path/to/parity_fixture.json \
  --base-archive path/to/contauri-mwe-base-v5.tar.gz \
  --lang-archives-dir path/to/archives \
  --version v5 \
  --check-thresholds config/thresholds.json \
  --strict-parity
```

## License and data attribution

Code in this repository uses the Apache License 2.0 ([LICENSE](LICENSE)). Training and Stage 1 lexicon data come from commercial-safe subsets of PARSEME (CC BY 4.0), Universal Dependencies (CC BY 4.0, CC BY-SA 4.0, CC BY-SA 3.0), Wiktionary via Kaikki (CC BY-SA 4.0), Tatoeba (CC BY 2.0 FR), Wikipedia (CC BY-SA 4.0), and `jhu-clsp/mmBERT-small` (Apache-2.0).
