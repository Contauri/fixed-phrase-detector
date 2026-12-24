# Contauri fixed-phrase detector

This repository holds the 12-language on-device fixed-phrase (multiword expression) detector used by Contauri (`en`, `es`, `ca`, `fr`, `de`, `it`, `pt`, `nl`, `pl`, `sv`, `ru`, `uk`).

## Architecture (`v10` modular packs)

`UnifiedMweV4` runs a shared encoder (`jhu-clsp/mmBERT-small`, 12 layers, `SEQ_LEN=64`) split into one base pack and one pack per language. A learner downloads only the base pack and the languages they read.

1. **Shared base pack (`mwe_base`, `26.46 MB` tar.gz).**
   - `mwe_v4_L0_L4_noemb_int8.tflite` (`8.19 MB` raw, `6.86 MB` gz): INT8 layers 0 to 3 and the `L4` dual head taking pre-embedded `inputs_embeds: [1, 64, 384]`.
   - `mwe_v4_L4_L12_int8.tflite` (`15.79 MB` raw, `13.57 MB` gz): INT8 layers 4 to 11 and the `L12` dual head.
   - `emb_core.bin` (`EMB4` v1, `1.87 MB` raw, `1.72 MB` gz): shared INT4 blockwise-32 embeddings for `8,923` tokens used in 6 or more languages, tokens `0..999`, and `UNK` (`id=3`).
   - `mwe_bpe.bin` (`MBPE` v3, `5.76 MB` raw / `6,037,796` bytes, `4.31 MB` gz): slim columnar memory-mapped binary tokenizer with a 28-byte header, only the `20,977` single-codepoint UTF-8 and `<0xXX>` byte tokens, sorted 5-byte `(left_id << 18) | right_id` keys, and packed 5-byte `(rank << 18) | merged_id` values.
   - `base_config.json`: schema v7 sequence limits, `hidden_size = 384`, `L4` early-exit gates (`tau = 2.5`, `ov_max = 0.25`), and `compat_id = 35d37727f912c610` (first 16 hex characters of the SHA-256 of the two TFLite files, `emb_core.bin`, `mwe_bpe.bin`, and canonical model dimension JSON).
2. **Per-language pack (`mwe_lang_<lang>`, `1.11-6.01 MB` tar.gz each).**
   - `emb.bin` (`EMB4` v1 delta): memory-mapped INT4 blockwise-32 embeddings for tokens absent from `emb_core.bin`. Runtime lookup checks the language delta table first, then `emb_core.bin`, then `UNK`.
   - `stage1.bin` (`MWE1` v1, single language slice): memory-mapped Stage 1 lexicon supporting contiguous tries, English slot templates, separable and particle verbs, reflexive verbs, flexible 2 to 3 token frames, Slavic allomorphs, Romance enclitic infinitives and gerunds, hyphenated enclitics, and `l'/s'/m'/t'` clitic stripping. Blocked hits never consume neural candidate slots (`MAX_CANDS = 16`), and `fast_path` hits bypass the cap.
   - `thresholds.json`: schema v7 per-language `s1_th`, `ov_th`, and `use_ov` values sourced from [config/thresholds.json](config/thresholds.json), plus matching `compat_id`.

`v10` retrains `UnifiedMweV4` with `v9` Stage 1 candidate features, `+2,303` semicolon clause rows, balanced symmetric hard-example mining (`390` FPs, `494` FNs), exact-match QAT (INT4 blockwise-32 embeddings and INT8 channelwise linear layers with FP32 teacher distillation), fresh dual-stage `L0_L4_noemb_int8` and `L4_L12_int8` exports, and recalibrated per-language thresholds.

## Per-language pack sizes and gold metrics (`v10`)

`Ship EE` reports the on-device configuration from [config/thresholds.json](config/thresholds.json) with `L4` early exit enabled (`tau = 2.5`, `ov_max = 0.25`). The last three columns compare `v10` apples-to-apples against the full-vocab FP32 R2 reference (`modeB`, `use_ov = true`, `ov_th = max(r2_th, 2.5)`) at R2's F1-optimal threshold. Raw metrics are saved in [eval/modular_eval_report.json](eval/modular_eval_report.json). Previous reports stay in [eval/v9_modular_eval_report.json](eval/v9_modular_eval_report.json) and [eval/v8_modular_eval_report.json](eval/v8_modular_eval_report.json).

| Lang | Archive (`tar.gz`) | Delta `emb.bin` (`vocab`) | `stage1.bin` raw | `extraOovPct` | Ship EE P / R / F1 (`ee%`) | `modeB@r2_th` L12 / EE | R2 F1 (`dL12` / `dEE`) | `s1_th` | `ov_th` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `en` | `3.41 MB` | `2.70 MB` (`12,857`) | `2.59 MB` | `1.040%` | `0.8061` / `0.6752` / `73.49%` (`79.7%`) (`en_teacher`) | `74.24%` / `73.45%` | `75.3%` (`-1.06` / `-1.85 pp`) | `0.5` | Off |
| `es` | `3.31 MB` | `2.75 MB` (`13,100`) | `2.58 MB` | `1.130%` | `0.7680` / `0.5926` / `66.90%` (`63.1%`) | `66.89%` / `66.89%` | `66.2%` (`+0.69` / `+0.69 pp`) | `0.0` | `3.0` |
| `ca` | `1.58 MB` | `1.63 MB` (`7,773`) | `0.27 MB` | `0.982%` | `0.7607` / `0.5742` / `65.44%` (`55.4%`) | `66.89%` / `67.11%` | `64.6%` (`+2.29` / `+2.51 pp`) | `3.0` | `3.5` |
| `fr` | `6.01 MB` | `3.53 MB` (`16,804`) | `8.79 MB` | `0.348%` | `0.5698` / `0.4232` / `48.57%` (`81.7%`) | `50.62%` / `50.96%` | `50.5%` (`+0.12` / `+0.46 pp`) | `1.5` | Off |
| `de` | `2.50 MB` | `2.02 MB` (`9,637`) | `2.05 MB` | `1.325%` | `0.7586` / `0.5867` / `66.17%` (`64.0%`) | `69.12%` / `68.15%` | `71.2%` (`-2.08` / `-3.05 pp`) | `0.0` | `2.5` |
| `it` | `2.16 MB` | `1.86 MB` (`8,880`) | `1.44 MB` | `0.973%` | `0.7182` / `0.6220` / `66.67%` (`61.7%`) | `66.13%` / `65.60%` | `68.6%` (`-2.47` / `-3.00 pp`) | `1.5` | `3.0` |
| `pt` | `2.62 MB` | `2.34 MB` (`11,140`) | `1.45 MB` | `0.911%` | `0.7647` / `0.6190` / `68.42%` (`67.4%`) (`pt_teacher`) | `68.94%` / `68.42%` | `69.5%` (`-0.56` / `-1.08 pp`) | `0.5` | `2.5` |
| `nl` | `1.69 MB` | `1.57 MB` (`7,476`) | `0.75 MB` | `1.650%` | `0.7667` / `0.5750` / `65.71%` (`67.4%`) (`nl_teacher`) | `67.59%` / `67.13%` | `67.1%` (`+0.49` / `+0.03 pp`) | `0.0` | `2.5` |
| `pl` | `1.82 MB` | `1.17 MB` (`5,571`) | `2.59 MB` | `2.029%` | `0.8118` / `0.6571` / `72.63%` (`62.5%`) | `72.45%` / `72.54%` | `73.3%` (`-0.85` / `-0.76 pp`) | `1.5` | `2.5` |
| `sv` | `1.34 MB` | `1.29 MB` (`6,138`) | `0.45 MB` | `0.519%` | `0.7027` / `0.6533` / `67.71%` (`67.8%`) | `67.00%` / `67.00%` | `66.8%` (`+0.20` / `+0.20 pp`) | `1.0` | `3.0` |
| `ru` | `2.68 MB` | `1.63 MB` (`7,781`) | `4.56 MB` | `0.497%` | `0.8000` / `0.6022` / `68.71%` (`56.0%`) | `66.67%` / `68.64%` | `68.7%` (`-2.03` / `-0.06 pp`) | `1.0` | `3.0` |
| `uk` | `1.11 MB` | `1.07 MB` (`5,113`) | `0.48 MB` | `0.372%` | `0.7429` / `0.7536` / `74.82%` (`71.5%`) | `75.52%` / `73.10%` | `78.0%` (`-2.48` / `-4.90 pp`) | `2.0` | `3.5` |

Across all 13 gold evaluation sets, `v10` moved macro `Ship EE` F1 from `61.58%` (`v9`) to `63.98%` (`+2.40 pp`). Across the 12 primary sets (excluding noisy `en`), macro `Ship EE` F1 rose from `64.44%` to `67.10%` (`+2.67 pp`). Biggest `Ship EE` gains over `v9`: `pt +6.41 pp`, `es +6.23 pp`, `pl +5.59 pp`, `de +5.01 pp`, `ca +3.79 pp`, `sv +1.40 pp`, `nl +1.05 pp`, and `en_teacher +0.94 pp`. On the noisy `en` test split (threshold `0.5`), `v10` `Ship EE` scored `P=0.1949`, `R=0.4161`, `F1=26.54%` (`ee=75.7%`).

## Verification summary (`v10`)

- **Parity fixture (`56` rows):** `56/56` core+delta `EMB4` matches, `56/56` Stage 1 matches, and `56/56` phrase matches locally with `ai-edge-litert==2.4.1`, with `0` mismatches.
- **Real-book smoke suite ([eval/real_book_smoke.json](eval/real_book_smoke.json), `22` cases across all 12 languages):** `22/22` passed, covering semicolon clause narrowing, curly apostrophes, English `V + GAP` slots, verb homographs, blocked negative controls, PT/CA/ES enclitics, Polish acutes, and Cyrillic combining stress marks.
- **Deterministic archive checks:** `verify_tar_archive` rejects hidden files, macOS `._*` AppleDouble entries, nested paths, symlinks, and missing or extra members.
- **Host CPU latency (`304` `dev_gen` candidates in `export_modular_v4.py`):** `12.26 ms` p50 and `12.51 ms` p95 (`lo_p50=4.16 ms`, `hi_p50=8.10 ms`).
- **FP32 to modular LiteRT parity (`304` `dev_gen` candidates, exact-match QAT):** `pearson_r_12 = 0.99541` (up from `0.98753` in `v9`), `pearson_r_4 = 0.99647` (up from `0.99005`), and `mae_12 = 0.5517`.

Run unit tests and syntax checks:

```sh
python3 -m pip install numpy==2.5.5
python3 -m unittest discover -s tests -v
python3 -m py_compile train/*.py tool/*.py
shellcheck tool/publish-model-pack.sh
```

Verify unpacked modular `v10` release directories without PyTorch (pinned CI environment `ai-edge-litert==2.4.1 numpy==2.5.5`):

```sh
python3 tool/verify-release-pack.py \
  --base-dir path/to/base \
  --langs-dir path/to/lang \
  --fixture path/to/parity_fixture.json \
  --base-archive path/to/contauri-mwe-base-v10.tar.gz \
  --lang-archives-dir path/to/archives \
  --version v10 \
  --check-thresholds config/thresholds.json \
  --smoke-suite eval/real_book_smoke.json \
  --strict-parity \
  --max-mismatches 0
```

## Client preprocessing contract

Clients must match these rules before calling Stage 1 or LiteRT inference:

1. **Unicode normalization.** Normalize words to NFC before `MBPE` v3 lookup.
2. **Script-scoped combining acute stripping.** Strip `\u0301` only when it attaches to a Cyrillic character. Never strip acute marks globally over Latin letters such as Polish `ć`, `ń`, `ś`, `ź`, or Romance accented vowels.
3. **Curly apostrophes.** Normalize `\u2019` and `\u2018` to ASCII `'`.
4. **Romance enclitics.** Strip PT `-lo/-la/-los/-las/-lhe/-lhes` and hyphenated enclitics (such as `deu-se` and `donant-se`), and handle ES gerund enclitics (such as `dándose`).
5. **Semicolon clause narrowing.** When a sentence contains `;`, narrow MWE scoring to the `;`-delimited clause containing the tapped word using `clause_slice_for` in [train/stage1_matcher.py](train/stage1_matcher.py). Keep the full sentence for UI display.

## End-to-end reproduction

Run these steps in order to build, train, calibrate, package, verify, and publish a release:

```sh
python3 train/build_lexicon.py ...
python3 train/clean_stage1.py ...
python3 train/build_v10_data.py \
  --train-in data/train_r2.jsonl \
  --dev-gen-in data/dev_gen.jsonl \
  --dev-sonnet-in data/dev_sonnet_r2.jsonl \
  --v9-langs-dir build_v9/lang \
  --ckpt checkpoints/mwe-r2/winner_fp32.pt \
  --out-dir data/v10
python3 train/train_v4.py \
  --train-jsonl data/v10/train_12lang_v10.jsonl \
  --dev-gen-jsonl data/v10/dev_gen_12lang_v10.jsonl \
  --dev-teacher-jsonl data/v10/dev_sonnet_12lang_v10.jsonl \
  --vocab-ids data/vocab_ids_12lang.json \
  --init-checkpoint checkpoints/mwe-r2/winner_fp32.pt \
  --out-dir checkpoints/mwe-v10 \
  --epochs 2 --batch 48 --lr-bb 2e-5 --lr-heads 1.5e-4 \
  --qat-epochs 2 --qat-lr-bb 1e-5 --qat-lr-heads 5e-5 --qat-linear-bits 8 --qat-distill-weight 0.5 \
  --eval-epoch0
python3 train/export_modular_v4.py ...
python3 train/calibrate_thresholds.py \
  --base-dir build/base \
  --langs-dir build/lang \
  --eval-dir data/eval \
  --min-precision 0.75 \
  --min-s1-th 0.0
python3 train/export_pack.py \
  --version v10 \
  --modular-dir build \
  --source-fixture data/source_fixture.json \
  --out-dir dist/v10
python3 tool/verify-release-pack.py \
  --base-dir build/base \
  --langs-dir build/lang \
  --fixture dist/v10/parity_fixture.json \
  --base-archive dist/v10/contauri-mwe-base-v10.tar.gz \
  --lang-archives-dir dist/v10 \
  --version v10 \
  --check-thresholds config/thresholds.json \
  --smoke-suite eval/real_book_smoke.json \
  --strict-parity \
  --max-mismatches 0
bash tool/publish-model-pack.sh v10 dist/v10
```

`train/export_pack.py` writes deterministic `.tar.gz` archives with `mtime=0`, normalized permissions, and zero OS metadata entries.

## Design notes and lessons learned

- **Exact-match QAT eliminates post-training drift.** Matching INT4 blockwise-32 embeddings and INT8 channelwise linear layers during fine-tuning raised FP32-to-LiteRT `pearson_r_12` from `0.98753` to `0.99541` (`pearson_r_4` from `0.99005` to `0.99647`).
- **Never treat unlabeled Stage 1 hits as negatives.** Injecting unmatched `v9` Stage 1 hits as literal negatives on `parseme_gold` poisoned non-verbal idioms such as `"can't help"` because PARSEME labels verbal MWEs only. Refreshing features on existing labeled candidates without adding unlabeled negatives lifted `Ship EE` F1 across 11 of 12 languages.
- **Aggregate F1 hides reader-facing bugs.** Every real-book miss belongs in [eval/real_book_smoke.json](eval/real_book_smoke.json) alongside academic benchmarks.
- **Never truncate parity fixtures.** Truncating long rows at 48 tokens masks Python-to-Kotlin alignment differences. Keep full surface tokens in `parity_fixture.json`.

## License and data attribution

Code in this repository uses the Apache License 2.0 ([LICENSE](LICENSE)). Training and Stage 1 lexicon data come from commercial-safe subsets of PARSEME (CC BY 4.0), Universal Dependencies (CC BY 4.0, CC BY-SA 4.0, CC BY-SA 3.0), Wiktionary via Kaikki (CC BY-SA 4.0), Tatoeba (CC BY 2.0 FR), Wikipedia (CC BY-SA 4.0), and `jhu-clsp/mmBERT-small` (Apache-2.0).
