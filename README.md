# Contauri fixed-phrase detector

This repository holds the 12-language on-device fixed-phrase (multiword expression) detector used by Contauri (`en`, `es`, `ca`, `fr`, `de`, `it`, `pt`, `nl`, `pl`, `sv`, `ru`, `uk`).

## Architecture (`v6` modular packs)

`UnifiedMweV4` runs a shared encoder (`jhu-clsp/mmBERT-small`, 12 layers, `SEQ_LEN=64`) split into one base pack and one pack per language. A learner downloads only the base pack and the languages they read.

1. **Shared base pack (`mwe_base`, `26.67 MB` gz).**
   - `mwe_v4_L0_L4_noemb_int8.tflite` (`8.19 MB` raw, `6.86 MB` gz): INT8 layers 0-3 and the `L4` dual head taking pre-embedded `inputs_embeds: [1, 64, 384]`.
   - `mwe_v4_L4_L12_int8.tflite` (`15.79 MB` raw, `13.58 MB` gz): INT8 layers 4-11 and the `L12` dual head.
   - `emb_core.bin` (`EMB4` v1, `2.10 MB` raw, `1.93 MB` gz): shared INT4 blockwise-32 embeddings for `10,006` tokens used in 6 or more languages, tokens `0..999`, and `UNK` (`id=3`).
   - `mwe_bpe.bin` (`MBPE` v3, `5.76 MB` raw / `6,037,796` bytes, `4.31 MB` gz): slim columnar memory-mapped binary tokenizer with a 28-byte header, only the `20,977` single-codepoint UTF-8 and `<0xXX>` byte tokens, sorted 5-byte `(left_id << 18) | right_id` keys, and packed 5-byte `(rank << 18) | merged_id` values.
   - `base_config.json`: schema v7 sequence limits, `hidden_size = 384`, `L4` early-exit gates (`tau = 2.5`, `ov_max = 0.25`), and `compat_id = 1a5571fc674d8885` (first 16 hex characters of the SHA-256 of `mwe_v4_L0_L4_noemb_int8.tflite`, `mwe_v4_L4_L12_int8.tflite`, `emb_core.bin`, `mwe_bpe.bin`, and canonical model dimension JSON).
2. **Per-language pack (`mwe_lang_<lang>`, `1.14-4.67 MB` gz each).**
   - `emb.bin` (`EMB4` v1 delta): memory-mapped INT4 blockwise-32 embeddings for tokens absent from `emb_core.bin`. Runtime lookup checks the language delta table first, then `emb_core.bin`, then `UNK`.
   - `stage1.bin` (`MWE1` v1, single language slice): memory-mapped Stage 1 lexicon supporting contiguous tries, English slot templates, separable/particle verbs, reflexive verbs, flexible 2-3 token frames, Slavic allomorphs, Romance enclitic infinitives, and `l'/s'/m'/t'` clitic stripping.
   - `thresholds.json`: schema v7 per-language `s1_th`, `ov_th`, `use_ov` values sourced from [config/thresholds.json](config/thresholds.json), plus matching `compat_id`.

## Per-language pack sizes and Gold metrics (`v6`)

Gold metrics are evaluated at the shipped real-book precision thresholds from [config/thresholds.json](config/thresholds.json). `extraOovPct` measures extra OOV tokens on held-out eval texts relative to the full 64k vocabulary.

| Lang | Archive (`gz`) | Delta `emb.bin` raw (`vocab`) | `stage1.bin` raw | `extraOovPct` | Gold P | Gold R | Gold F1 | `s1_th` | `ov_th` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `en` | `3.39 MB` | `2.66 MB` (`12,701`) | `2.62 MB` | `0.946%` | `0.8313` (`en_teacher`) | `0.5897` | `0.6900` | `1.5` | Off |
| `es` | `3.27 MB` | `2.76 MB` (`13,155`) | `2.39 MB` | `1.066%` | `0.7879` | `0.4815` | `0.5977` | `1.0` | Off |
| `ca` | `1.54 MB` | `1.58 MB` (`7,547`) | `0.26 MB` | `0.889%` | `0.7619` | `0.5161` | `0.6154` | `2.0` | Off |
| `fr` | `4.67 MB` | `2.98 MB` (`14,189`) | `6.43 MB` | `0.473%` | `0.5714` | `0.4066` | `0.4752` | `1.5` | Off |
| `de` | `2.45 MB` | `1.97 MB` (`9,369`) | `2.06 MB` | `1.278%` | `0.8043` | `0.4933` | `0.6116` | `1.0` | Off |
| `it` | `2.11 MB` | `1.83 MB` (`8,730`) | `1.34 MB` | `0.925%` | `0.7576` | `0.5906` | `0.6637` | `1.5` | `3.0` |
| `pt` | `2.60 MB` | `2.33 MB` (`11,103`) | `1.40 MB` | `0.881%` | `0.9079` (`pt_teacher`) | `0.4694` | `0.6188` | `2.5` | Off |
| `nl` | `1.66 MB` | `1.53 MB` (`7,280`) | `0.75 MB` | `1.582%` | `0.8000` (`nl_teacher`) | `0.5000` | `0.6154` | `1.0` | `3.0` |
| `pl` | `1.82 MB` | `1.14 MB` (`5,455`) | `2.65 MB` | `1.859%` | `0.8493` | `0.5905` | `0.6966` | `1.0` | `3.0` |
| `sv` | `1.29 MB` | `1.23 MB` (`5,879`) | `0.46 MB` | `0.503%` | `0.7176` | `0.6131` | `0.6612` | `1.5` | `3.0` |
| `ru` | `2.69 MB` | `1.65 MB` (`7,863`) | `4.52 MB` | `0.478%` | `0.8361` | `0.5484` | `0.6623` | `1.0` | `3.0` |
| `uk` | `1.14 MB` | `1.10 MB` (`5,224`) | `0.48 MB` | `0.372%` | `0.7397` | `0.7826` | `0.7606` | `1.0` | `2.5` |

On the noisy `en` test split (same threshold `1.5`), `v6` scored `P=0.2170`, `R=0.4015`, `F1=0.2817`.

## Verification summary (`v6`)

- **Parity fixture (`44` rows: `36` real-book rows across 12 languages plus `8` stress rows covering `> 48` words, `> 62` BPE subwords, `> 16` Stage 1 hits, and NFD Unicode):** `44/44` core+delta `EMB4` matches, `44/44` Stage 1 matches, `44/44` phrase matches, `0` mismatches.
- **Neural execution split (`metrics.json`):** `38` neural rows and `6` skipped rows (no active Stage 1 hits and `use_ov = false`), `47.4%` `L4` early-exit rate among neural rows.
- **Host CPU latency on neural rows (XNNPACK, `metrics.json`):** `14.90 ms` p50, `15.37 ms` p95.
- **FP32 to modular LiteRT parity (`304` `dev_gen` candidates):** `pearson_r_12 = 0.9951`, `pearson_r_4 = 0.99716`, `mae_12 = 0.4951`.

Run unit tests and syntax checks:

```sh
python3 -m unittest discover -s tests -v
python3 -m py_compile train/*.py tool/*.py
shellcheck tool/publish-model-pack.sh
```

Verify unpacked modular `v6` release directories without PyTorch:

```sh
python3 tool/verify-release-pack.py \
  --base-dir path/to/base \
  --langs-dir path/to/lang \
  --fixture path/to/parity_fixture.json \
  --base-archive path/to/contauri-mwe-base-v6.tar.gz \
  --lang-archives-dir path/to/archives \
  --version v6 \
  --check-thresholds config/thresholds.json \
  --strict-parity
```

## License and data attribution

Code in this repository uses the Apache License 2.0 ([LICENSE](LICENSE)). Training and Stage 1 lexicon data come from commercial-safe subsets of PARSEME (CC BY 4.0), Universal Dependencies (CC BY 4.0, CC BY-SA 4.0, CC BY-SA 3.0), Wiktionary via Kaikki (CC BY-SA 4.0), Tatoeba (CC BY 2.0 FR), Wikipedia (CC BY-SA 4.0), and `jhu-clsp/mmBERT-small` (Apache-2.0).
