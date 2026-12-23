# Contauri fixed-phrase detector

This repository holds the 12-language on-device fixed-phrase (multiword expression) detector used by Contauri (`en`, `es`, `ca`, `fr`, `de`, `it`, `pt`, `nl`, `pl`, `sv`, `ru`, `uk`).

## Architecture (`v4` modular packs)

`UnifiedMweV4` runs a shared encoder (`jhu-clsp/mmBERT-small`, 12 layers, `SEQ_LEN=64`) split into one base pack and one pack per language. A learner downloads only the base pack and the languages they read.

1. **Shared base pack (`mwe_base`, `25.33 MB` gz).**
   - `mwe_v4_L0_L4_noemb_int8.tflite` (`8.19 MB` raw, `6.86 MB` gz): INT8 layers 0-3 and the `L4` dual head taking pre-embedded `inputs_embeds: [1, 64, 384]`.
   - `mwe_v4_L4_L12_int8.tflite` (`15.79 MB` raw, `13.58 MB` gz): INT8 layers 4-11 and the `L12` dual head.
   - `mwe_bpe.bin` (`9.46 MB` raw, `4.91 MB` gz): `MBPE` v1 binary tokenizer.
   - `base_config.json`: schema v5 sequence limits, `hidden_size = 384`, and `L4` early-exit gates (`tau = 2.5`, `ov_max = 0.25`).
2. **Per-language pack (`mwe_lang_<lang>`, `1.37-8.31 MB` gz each).**
   - `emb.bin` (`EMB4` v1): memory-mapped per-language INT4 blockwise-32 embedding table with sorted `u32` token IDs, IEEE-754 binary16 scales, and `UNK` fallback.
   - `stage1.bin` (`MWE1` v1, single language slice): memory-mapped Stage 1 lexicon supporting contiguous tries, English slot templates, separable/particle verbs, reflexive verbs, flexible 2-3 token frames, Slavic allomorphs, Romance enclitic infinitives, and `l'/s'/m'/t'` clitic stripping.
   - `thresholds.json`: schema v5 per-language `s1_th`, `ov_th`, and `use_ov` values sourced from [config/thresholds.json](config/thresholds.json).

## Per-language pack sizes (`v4`)

| Lang | Archive (`gz`) | `emb.bin` raw (`vocab`) | `stage1.bin` raw | `s1_th` | `ov_th` |
| --- | --- | --- | --- | --- | --- |
| `en` | `5.14 MB` | `4.53 MB` (`21,574`) | `2.73 MB` | `1.5` | Off |
| `es` | `5.00 MB` | `4.65 MB` (`22,149`) | `2.39 MB` | `1.0` | Off |
| `ca` | `3.15 MB` | `3.34 MB` (`15,911`) | `0.26 MB` | `2.0` | Off |
| `fr` | `8.31 MB` | `5.85 MB` (`27,867`) | `9.24 MB` | `1.5` | Off |
| `de` | `4.02 MB` | `3.68 MB` (`17,522`) | `2.06 MB` | `1.0` | Off |
| `it` | `3.77 MB` | `3.63 MB` (`17,321`) | `1.35 MB` | `1.5` | `3.0` |
| `pt` | `4.31 MB` | `4.20 MB` (`19,999`) | `1.40 MB` | `2.5` | Off |
| `nl` | `3.17 MB` | `3.17 MB` (`15,130`) | `0.76 MB` | `1.0` | `3.0` |
| `pl` | `3.11 MB` | `2.55 MB` (`12,132`) | `2.66 MB` | `1.0` | `3.0` |
| `sv` | `2.71 MB` | `2.78 MB` (`13,242`) | `0.46 MB` | `1.5` | `3.0` |
| `ru` | `2.99 MB` | `1.98 MB` (`9,424`) | `4.52 MB` | `1.0` | `3.0` |
| `uk` | `1.37 MB` | `1.35 MB` (`6,429`) | `0.48 MB` | `1.0` | `2.5` |

## Verification summary (`v4`)

- **Parity fixture (`36` real-book rows across 12 languages):** `36/36` `EMB4` probe matches, `36/36` Stage 1 matches, `36/36` phrase matches, `0` mismatches.
- **Host CPU latency (XNNPACK):** `7.56 ms` p50, `16.81 ms` p95, `55.6%` `L4` early-exit rate.
- **FP32 to modular LiteRT parity:** `pearson_r_12 = 0.99676` on the 150-row `dev_gen` slice (`0.99903` with FP32 embeddings into `L0_L4_noemb_int8`).

Run unit tests and syntax checks:

```sh
python3 -m unittest discover -s tests -v
python3 -m py_compile train/*.py tool/*.py
shellcheck tool/publish-model-pack.sh
```

Verify unpacked modular `v4` release directories without PyTorch:

```sh
python3 tool/verify-release-pack.py \
  --base-dir path/to/base \
  --langs-dir path/to/lang \
  --fixture path/to/parity_fixture.json \
  --base-archive path/to/contauri-mwe-base-v4.tar.gz \
  --lang-archives-dir path/to/archives \
  --version v4 \
  --check-thresholds config/thresholds.json \
  --strict-parity
```

## License and data attribution

Code in this repository uses the Apache License 2.0 ([LICENSE](LICENSE)). Training and Stage 1 lexicon data come from commercial-safe subsets of PARSEME (CC BY 4.0), Universal Dependencies (CC BY 4.0, CC BY-SA 4.0, CC BY-SA 3.0), Wiktionary via Kaikki (CC BY-SA 4.0), Tatoeba (CC BY 2.0 FR), Wikipedia (CC BY-SA 4.0), and `jhu-clsp/mmBERT-small` (Apache-2.0).
