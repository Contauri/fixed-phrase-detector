# Contauri fixed-phrase detector

This repository holds the 12-language on-device fixed-phrase (multiword expression) detector used by Contauri (`en`, `es`, `ca`, `fr`, `de`, `it`, `pt`, `nl`, `pl`, `sv`, `ru`, `uk`).

## Architecture (`v8` modular packs)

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

## Per-language pack sizes and Gold metrics (`v8`)

`Ship EE` reports the actual on-device configuration from [config/thresholds.json](config/thresholds.json) with `L4` early exit enabled (`tau = 2.5`, `ov_max = 0.25`). The last three columns compare `v8` apples-to-apples against the full-vocab FP32 R2 reference (`modeB`, `use_ov = true`, `ov_th = max(r2_th, 2.5)`) at R2's F1-optimal threshold. Raw metrics are saved in [eval/v8_modular_eval_report.json](eval/v8_modular_eval_report.json).

| Lang | Archive (`gz`) | Delta `emb.bin` (`vocab`) | `stage1.bin` raw | `extraOovPct` | Ship EE P / R / F1 (`ee%`) | `modeB@r2_th` L12 / EE | R2 F1 (`dL12` / `dEE`) | `s1_th` | `ov_th` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `en` | `3.39 MB` | `2.66 MB` (`12,701`) | `2.62 MB` | `0.946%` | `0.8506` / `0.6325` / `72.55%` (`73.2%`) (`en_teacher`) | `73.68%` / `73.78%` | `75.3%` (`-1.62` / `-1.52 pp`) | `1.5` | Off |
| `es` | `3.27 MB` | `2.76 MB` (`13,155`) | `2.39 MB` | `1.066%` | `0.7670` / `0.4877` / `59.62%` (`70.6%`) | `65.29%` / `66.21%` | `66.2%` (`-0.91` / `+0.01 pp`) | `1.0` | Off |
| `ca` | `1.54 MB` | `1.58 MB` (`7,547`) | `0.26 MB` | `0.889%` | `0.7387` / `0.5290` / `61.65%` (`72.9%`) | `66.21%` / `66.44%` | `64.6%` (`+1.61` / `+1.84 pp`) | `2.0` | Off |
| `fr` | `4.67 MB` | `2.98 MB` (`14,189`) | `6.43 MB` | `0.473%` | `0.5739` / `0.4108` / `47.88%` (`78.5%`) | `49.72%` / `49.89%` | `50.5%` (`-0.78` / `-0.61 pp`) | `1.5` | Off |
| `de` | `2.45 MB` | `1.97 MB` (`9,369`) | `2.06 MB` | `1.278%` | `0.8043` / `0.4933` / `61.16%` (`65.0%`) | `71.64%` / `70.68%` | `71.2%` (`+0.44` / `-0.52 pp`) | `1.0` | Off |
| `it` | `2.11 MB` | `1.83 MB` (`8,730`) | `1.34 MB` | `0.925%` | `0.7333` / `0.6063` / `66.38%` (`61.1%`) | `68.85%` / `68.03%` | `68.6%` (`+0.25` / `-0.57 pp`) | `1.5` | `3.0` |
| `pt` | `2.60 MB` | `2.33 MB` (`11,103`) | `1.40 MB` | `0.881%` | `0.8659` / `0.4830` / `62.01%` (`76.5%`) (`pt_teacher`) | `68.68%` / `69.17%` | `69.5%` (`-0.82` / `-0.33 pp`) | `2.5` | Off |
| `nl` | `1.66 MB` | `1.53 MB` (`7,280`) | `0.75 MB` | `1.582%` | `0.8077` / `0.5250` / `63.64%` (`64.6%`) (`nl_teacher`) | `66.67%` / `66.19%` | `67.1%` (`-0.43` / `-0.91 pp`) | `1.0` | `3.0` |
| `pl` | `1.82 MB` | `1.14 MB` (`5,455`) | `2.65 MB` | `1.859%` | `0.8243` / `0.5810` / `68.16%` (`61.5%`) | `72.34%` / `70.97%` | `73.3%` (`-0.96` / `-2.33 pp`) | `1.0` | `3.0` |
| `sv` | `1.29 MB` | `1.23 MB` (`5,879`) | `0.46 MB` | `0.503%` | `0.7022` / `0.6281` / `66.31%` (`64.4%`) | `65.65%` / `65.66%` | `66.8%` (`-1.15` / `-1.14 pp`) | `1.5` | `3.0` |
| `ru` | `2.69 MB` | `1.65 MB` (`7,863`) | `4.52 MB` | `0.478%` | `0.8413` / `0.5699` / `67.95%` (`52.5%`) | `66.67%` / `67.47%` | `68.7%` (`-2.03` / `-1.23 pp`) | `1.0` | `3.0` |
| `uk` | `1.14 MB` | `1.10 MB` (`5,224`) | `0.48 MB` | `0.372%` | `0.7200` / `0.7826` / `75.00%` (`69.0%`) | `76.06%` / `75.00%` | `78.0%` (`-1.94` / `-3.00 pp`) | `1.0` | `2.5` |

On the noisy `en` test split (threshold `1.5`), `v8` `ship_EE` scored `P=0.2068`, `R=0.4015`, `F1=27.30%` (`ee=70.8%`), and `modeB@r2_th` scored `28.09%` (`+0.69 pp`) at `L12` and `27.55%` (`+0.15 pp`) with early exit versus `R2=27.4%`.

Apples-to-apples against FP32 R2 `modeB`, `L12` quantization + INT4 delta embeddings stay within `-2.03 pp` to `+1.61 pp` across all 13 sets (beating R2 on `ca`, `en`, `de`, and `it`). The larger gap in `Ship EE` comes from intentionally raising `s1_th` and turning `use_ov` off on high-coverage languages to favor real-book precision.

## Verification summary (`v8`)

- **Parity fixture (`46` rows: `36` real-book rows across 12 languages plus `10` stress rows covering `> 48` words, `> 62` BPE subwords with active Stage 1, `> 16` hits, NFD Unicode, `is_blocked` filtering, and post-16 `fast_path` overflow):** `46/46` core+delta `EMB4` matches (sampled across blocks `0`, `1`, `6`, `11` plus direct `UNK=3` and `999999` fallback), `46/46` Stage 1 matches, `46/46` phrase matches locally with `ai-edge-litert==2.4.1`, `0` mismatches.
- **Neural execution split (`metrics.json`):** `40` neural rows and `6` skipped rows, `40.0%` `L4` early-exit rate among neural rows.
- **Host CPU latency on neural rows (XNNPACK, `ai-edge-litert==2.4.1`, `metrics.json`):** `14.84 ms` p50, `15.48 ms` p95.
- **FP32 to modular LiteRT parity (`134` `dev_gen` candidates after `is_blocked`/`is_fast_path` filtering):** `pearson_r_12 = 0.98757`, `pearson_r_4 = 0.99005`, `mae_12 = 0.3973`.

Run unit tests and syntax checks:

```sh
python3 -m pip install numpy==2.5.5
python3 -m unittest discover -s tests -v
python3 -m py_compile train/*.py tool/*.py
shellcheck tool/publish-model-pack.sh
```

Verify unpacked modular `v8` release directories without PyTorch (using the pinned CI environment `ai-edge-litert==2.4.1 numpy==2.5.5`). GitHub Actions runs `--strict-parity --max-mismatches 4`: a mismatch counts as borderline only if every Stage 1 diff is within `--borderline-margin` (`0.35`) of `s1_th`, every open-vocab diff flips within a `+-0.35` logit envelope of the decoder, or running the alternate `L4`/`L12` branch reproduces the expected spans identically. Any `emb4`, `stage1`, dropped/extra `fast_path`, or non-borderline phrase mismatch fails immediately.

```sh
python3 tool/verify-release-pack.py \
  --base-dir path/to/base \
  --langs-dir path/to/lang \
  --fixture path/to/parity_fixture.json \
  --base-archive path/to/contauri-mwe-base-v8.tar.gz \
  --lang-archives-dir path/to/archives \
  --version v8 \
  --check-thresholds config/thresholds.json \
  --strict-parity \
  --max-mismatches 0
```

## License and data attribution

Code in this repository uses the Apache License 2.0 ([LICENSE](LICENSE)). Training and Stage 1 lexicon data come from commercial-safe subsets of PARSEME (CC BY 4.0), Universal Dependencies (CC BY 4.0, CC BY-SA 4.0, CC BY-SA 3.0), Wiktionary via Kaikki (CC BY-SA 4.0), Tatoeba (CC BY 2.0 FR), Wikipedia (CC BY-SA 4.0), and `jhu-clsp/mmBERT-small` (Apache-2.0).
