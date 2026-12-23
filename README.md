# Contauri fixed-phrase detector

This repository holds the 12-language on-device fixed-phrase (multiword expression) detector used by Contauri (`en`, `es`, `ca`, `fr`, `de`, `it`, `pt`, `nl`, `pl`, `sv`, `ru`, `uk`).

## Architecture (`v7` modular packs)

`UnifiedMweV4` runs a shared encoder (`jhu-clsp/mmBERT-small`, 12 layers, `SEQ_LEN=64`) split into one base pack and one pack per language. A learner downloads only the base pack and the languages they read.

1. **Shared base pack (`mwe_base`, `26.67 MB` gz).**
   - `mwe_v4_L0_L4_noemb_int8.tflite` (`8.19 MB` raw, `6.86 MB` gz): INT8 layers 0-3 and the `L4` dual head taking pre-embedded `inputs_embeds: [1, 64, 384]`.
   - `mwe_v4_L4_L12_int8.tflite` (`15.79 MB` raw, `13.58 MB` gz): INT8 layers 4-11 and the `L12` dual head.
   - `emb_core.bin` (`EMB4` v1, `2.10 MB` raw, `1.93 MB` gz): shared INT4 blockwise-32 embeddings for `10,006` tokens used in 6 or more languages, tokens `0..999`, and `UNK` (`id=3`).
   - `mwe_bpe.bin` (`MBPE` v3, `5.76 MB` raw / `6,037,796` bytes, `4.31 MB` gz): slim columnar memory-mapped binary tokenizer with a 28-byte header, only the `20,977` single-codepoint UTF-8 and `<0xXX>` byte tokens, sorted 5-byte `(left_id << 18) | right_id` keys, and packed 5-byte `(rank << 18) | merged_id` values. Words are normalized to NFC before BPE lookup.
   - `base_config.json`: schema v7 sequence limits, `hidden_size = 384`, `L4` early-exit gates (`tau = 2.5`, `ov_max = 0.25`), and `compat_id = 1a5571fc674d8885` (first 16 hex characters of the SHA-256 of `mwe_v4_L0_L4_noemb_int8.tflite`, `mwe_v4_L4_L12_int8.tflite`, `emb_core.bin`, `mwe_bpe.bin`, and canonical model dimension JSON).
2. **Per-language pack (`mwe_lang_<lang>`, `1.14-4.67 MB` gz each).**
   - `emb.bin` (`EMB4` v1 delta): memory-mapped INT4 blockwise-32 embeddings for tokens absent from `emb_core.bin`. Runtime lookup checks the language delta table first, then `emb_core.bin`, then `UNK`.
   - `stage1.bin` (`MWE1` v1, single language slice): memory-mapped Stage 1 lexicon supporting contiguous tries, English slot templates, separable/particle verbs, reflexive verbs, flexible 2-3 token frames, Slavic allomorphs, Romance enclitic infinitives, and `l'/s'/m'/t'` clitic stripping. Blocked hits never consume neural candidate slots (`MAX_CANDS = 16`), and `fast_path` hits bypass the cap.
   - `thresholds.json`: schema v7 per-language `s1_th`, `ov_th`, `use_ov` values sourced from [config/thresholds.json](config/thresholds.json), plus matching `compat_id`.

## Per-language pack sizes and Gold metrics (`v7`)

Gold metrics are evaluated at the shipped real-book precision thresholds from [config/thresholds.json](config/thresholds.json) against the held-out R2 FP32 full-vocab reference (`modular_eval_report.json`). `extraOovPct` measures extra OOV tokens on held-out eval texts relative to the full 64k vocabulary.

| Lang | Archive (`gz`) | Delta `emb.bin` raw (`vocab`) | `stage1.bin` raw | `extraOovPct` | Gold P | Gold R | Gold F1 | R2 F1 | Delta | `s1_th` | `ov_th` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `en` | `3.39 MB` | `2.66 MB` (`12,701`) | `2.62 MB` | `0.946%` | `0.8313` (`en_teacher`) | `0.5897` | `0.6900` | `75.3%` | `-6.30 pp` | `1.5` | Off |
| `es` | `3.27 MB` | `2.76 MB` (`13,155`) | `2.39 MB` | `1.066%` | `0.7879` | `0.4815` | `0.5977` | `66.2%` | `-6.43 pp` | `1.0` | Off |
| `ca` | `1.54 MB` | `1.58 MB` (`7,547`) | `0.26 MB` | `0.889%` | `0.7619` | `0.5161` | `0.6154` | `64.6%` | `-3.06 pp` | `2.0` | Off |
| `fr` | `4.67 MB` | `2.98 MB` (`14,189`) | `6.43 MB` | `0.473%` | `0.5714` | `0.4066` | `0.4752` | `50.5%` | `-2.98 pp` | `1.5` | Off |
| `de` | `2.45 MB` | `1.97 MB` (`9,369`) | `2.06 MB` | `1.278%` | `0.8043` | `0.4933` | `0.6116` | `71.2%` | `-10.04 pp` | `1.0` | Off |
| `it` | `2.11 MB` | `1.83 MB` (`8,730`) | `1.34 MB` | `0.925%` | `0.7576` | `0.5906` | `0.6637` | `68.6%` | `-2.23 pp` | `1.5` | `3.0` |
| `pt` | `2.60 MB` | `2.33 MB` (`11,103`) | `1.40 MB` | `0.881%` | `0.9079` (`pt_teacher`) | `0.4694` | `0.6188` | `69.5%` | `-7.62 pp` | `2.5` | Off |
| `nl` | `1.66 MB` | `1.53 MB` (`7,280`) | `0.75 MB` | `1.582%` | `0.8000` (`nl_teacher`) | `0.5000` | `0.6154` | `67.1%` | `-5.56 pp` | `1.0` | `3.0` |
| `pl` | `1.82 MB` | `1.14 MB` (`5,455`) | `2.65 MB` | `1.859%` | `0.8493` | `0.5905` | `0.6966` | `73.3%` | `-3.64 pp` | `1.0` | `3.0` |
| `sv` | `1.29 MB` | `1.23 MB` (`5,879`) | `0.46 MB` | `0.503%` | `0.7176` | `0.6131` | `0.6612` | `66.8%` | `-0.68 pp` | `1.5` | `3.0` |
| `ru` | `2.69 MB` | `1.65 MB` (`7,863`) | `4.52 MB` | `0.478%` | `0.8361` | `0.5484` | `0.6623` | `68.7%` | `-2.47 pp` | `1.0` | `3.0` |
| `uk` | `1.14 MB` | `1.10 MB` (`5,224`) | `0.48 MB` | `0.372%` | `0.7397` | `0.7826` | `0.7606` | `78.0%` | `-1.94 pp` | `1.0` | `2.5` |

On the noisy `en` test split (same threshold `1.5`), `v7` scored `P=0.2170`, `R=0.4015`, `F1=0.2817` (`R2=27.4%`, `+0.77 pp`). All 12 real-language Gold sets currently trail the full-vocab FP32 R2 reference (`-0.68 pp` to `-10.04 pp`).

## Verification summary (`v7`)

- **Parity fixture (`44` rows: `36` real-book rows across 12 languages plus `8` stress rows covering `> 48` words, `> 62` BPE subwords with active Stage 1, `> 16` Stage 1 hits including `fast_path`, and NFD Unicode):** `44/44` core+delta `EMB4` matches (sampled across blocks `0`, `1`, `6`, `11`), `44/44` Stage 1 matches, `44/44` phrase matches locally with `ai-edge-litert==2.4.1`, `0` mismatches.
- **Neural execution split (`metrics.json`):** `38` neural rows and `6` skipped rows (no active non-blocked, non-fast-path Stage 1 hits and `use_ov = false`), `42.1%` `L4` early-exit rate among neural rows.
- **Host CPU latency on neural rows (XNNPACK, `ai-edge-litert==2.4.1`, `metrics.json`):** `15.12 ms` p50, `15.57 ms` p95.
- **FP32 to modular LiteRT parity (`304` `dev_gen` candidates):** `pearson_r_12 = 0.9951`, `pearson_r_4 = 0.99716`, `mae_12 = 0.4951`.

Run unit tests and syntax checks:

```sh
python3 -m unittest discover -s tests -v
python3 -m py_compile train/*.py tool/*.py
shellcheck tool/publish-model-pack.sh
```

Verify unpacked modular `v7` release directories without PyTorch (using the pinned CI environment `ai-edge-litert==2.4.1 numpy==2.5.5`). GitHub Actions runs `--strict-parity --max-mismatches 4` to allow up to 4 verified borderline XNNPACK x86_64 vs ARM64 rounding flips across 44 rows. Any `emb4`, `stage1`, or non-borderline phrase mismatch fails immediately.

```sh
python3 tool/verify-release-pack.py \
  --base-dir path/to/base \
  --langs-dir path/to/lang \
  --fixture path/to/parity_fixture.json \
  --base-archive path/to/contauri-mwe-base-v7.tar.gz \
  --lang-archives-dir path/to/archives \
  --version v7 \
  --check-thresholds config/thresholds.json \
  --strict-parity \
  --max-mismatches 0
```

## License and data attribution

Code in this repository uses the Apache License 2.0 ([LICENSE](LICENSE)). Training and Stage 1 lexicon data come from commercial-safe subsets of PARSEME (CC BY 4.0), Universal Dependencies (CC BY 4.0, CC BY-SA 4.0, CC BY-SA 3.0), Wiktionary via Kaikki (CC BY-SA 4.0), Tatoeba (CC BY 2.0 FR), Wikipedia (CC BY-SA 4.0), and `jhu-clsp/mmBERT-small` (Apache-2.0).
