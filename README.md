# Contauri fixed-phrase detector

This repository holds the 12-language on-device fixed-phrase (multiword expression) detector used by Contauri (`en`, `es`, `ca`, `fr`, `de`, `it`, `pt`, `nl`, `pl`, `sv`, `ru`, `uk`).

## Architecture (`v9` modular packs)

`UnifiedMweV4` runs a shared encoder (`jhu-clsp/mmBERT-small`, 12 layers, `SEQ_LEN=64`) split into one base pack and one pack per language. A learner downloads only the base pack and the languages they read.

1. **Shared base pack (`mwe_base`, `26.69 MB` tar.gz / `26.70 MB` component gz).**
   - `mwe_v4_L0_L4_noemb_int8.tflite` (`8.19 MB` raw, `6.86 MB` gz): INT8 layers 0 to 3 and the `L4` dual head taking pre-embedded `inputs_embeds: [1, 64, 384]`.
   - `mwe_v4_L4_L12_int8.tflite` (`15.79 MB` raw, `13.58 MB` gz): INT8 layers 4 to 11 and the `L12` dual head.
   - `emb_core.bin` (`EMB4` v1, `2.12 MB` raw, `1.95 MB` gz): shared INT4 blockwise-32 embeddings for `10,111` tokens used in 6 or more languages, tokens `0..999`, and `UNK` (`id=3`).
   - `mwe_bpe.bin` (`MBPE` v3, `5.76 MB` raw / `6,037,796` bytes, `4.31 MB` gz): slim columnar memory-mapped binary tokenizer with a 28-byte header, only the `20,977` single-codepoint UTF-8 and `<0xXX>` byte tokens, sorted 5-byte `(left_id << 18) | right_id` keys, and packed 5-byte `(rank << 18) | merged_id` values.
   - `base_config.json`: schema v7 sequence limits, `hidden_size = 384`, `L4` early-exit gates (`tau = 2.5`, `ov_max = 0.25`), and `compat_id = 417cde8a7583bbdd` (first 16 hex characters of the SHA-256 of the two TFLite files, `emb_core.bin`, `mwe_bpe.bin`, and canonical model dimension JSON).
2. **Per-language pack (`mwe_lang_<lang>`, `1.13-5.93 MB` tar.gz each).**
   - `emb.bin` (`EMB4` v1 delta): memory-mapped INT4 blockwise-32 embeddings for tokens absent from `emb_core.bin`. Runtime lookup checks the language delta table first, then `emb_core.bin`, then `UNK`.
   - `stage1.bin` (`MWE1` v1, single language slice): memory-mapped Stage 1 lexicon supporting contiguous tries, English slot templates, separable and particle verbs, reflexive verbs, flexible 2 to 3 token frames, Slavic allomorphs, Romance enclitic infinitives and gerunds, hyphenated enclitics, and `l'/s'/m'/t'` clitic stripping. Blocked hits never consume neural candidate slots (`MAX_CANDS = 16`), and `fast_path` hits bypass the cap.
   - `thresholds.json`: schema v7 per-language `s1_th`, `ov_th`, and `use_ov` values sourced from [config/thresholds.json](config/thresholds.json), plus matching `compat_id`.

`v9` reuses the `v8` LiteRT weights and rebuilds all 12 Stage 1 lexicons to fix closed-class verb homographs, preserve Latin acute diacritics, normalize curly apostrophes, add PT/CA/ES enclitic rules, and add missing English `V + GAP` slot templates.

## Per-language pack sizes and gold metrics (`v9`)

`Ship EE` reports the on-device configuration from [config/thresholds.json](config/thresholds.json) with `L4` early exit enabled (`tau = 2.5`, `ov_max = 0.25`). The last three columns compare `v9` apples-to-apples against the full-vocab FP32 R2 reference (`modeB`, `use_ov = true`, `ov_th = max(r2_th, 2.5)`) at R2's F1-optimal threshold. Raw metrics are saved in [eval/modular_eval_report.json](eval/modular_eval_report.json). The `v8` report stays in [eval/v8_modular_eval_report.json](eval/v8_modular_eval_report.json).

| Lang | Archive (`tar.gz`) | Delta `emb.bin` (`vocab`) | `stage1.bin` raw | `extraOovPct` | Ship EE P / R / F1 (`ee%`) | `modeB@r2_th` L12 / EE | R2 F1 (`dL12` / `dEE`) | `s1_th` | `ov_th` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `en` | `3.36 MB` | `2.65 MB` (`12,616`) | `2.59 MB` | `0.946%` | `0.8506` / `0.6325` / `72.55%` (`72.8%`) (`en_teacher`) | `74.24%` / `74.34%` | `75.3%` (`-1.06` / `-0.96 pp`) | `1.5` | Off |
| `es` | `3.24 MB` | `2.68 MB` (`12,761`) | `2.58 MB` | `1.066%` | `0.7714` / `0.5000` / `60.67%` (`69.4%`) | `65.53%` / `66.44%` | `66.2%` (`-0.67` / `+0.24 pp`) | `1.0` | Off |
| `ca` | `1.53 MB` | `1.57 MB` (`7,464`) | `0.27 MB` | `0.889%` | `0.7387` / `0.5290` / `61.65%` (`71.0%`) | `66.21%` / `66.21%` | `64.6%` (`+1.61` / `+1.61 pp`) | `2.0` | Off |
| `fr` | `5.93 MB` | `3.44 MB` (`16,408`) | `8.79 MB` | `0.268%` | `0.5694` / `0.4170` / `48.14%` (`75.6%`) | `50.56%` / `50.73%` | `50.5%` (`+0.06` / `+0.23 pp`) | `1.5` | Off |
| `de` | `2.43 MB` | `1.95 MB` (`9,275`) | `2.05 MB` | `1.278%` | `0.8043` / `0.4933` / `61.16%` (`65.6%`) | `71.64%` / `70.68%` | `71.2%` (`+0.44` / `-0.52 pp`) | `1.0` | Off |
| `it` | `2.13 MB` | `1.83 MB` (`8,706`) | `1.44 MB` | `0.925%` | `0.7264` / `0.6063` / `66.09%` (`61.1%`) | `68.57%` / `67.76%` | `68.6%` (`-0.03` / `-0.84 pp`) | `1.5` | `3.0` |
| `pt` | `2.56 MB` | `2.27 MB` (`10,827`) | `1.45 MB` | `0.841%` | `0.8659` / `0.4830` / `62.01%` (`76.9%`) (`pt_teacher`) | `68.68%` / `69.17%` | `69.5%` (`-0.82` / `-0.33 pp`) | `2.5` | Off |
| `nl` | `1.65 MB` | `1.51 MB` (`7,219`) | `0.75 MB` | `1.582%` | `0.8113` / `0.5375` / `64.66%` (`64.9%`) (`nl_teacher`) | `67.61%` / `67.14%` | `67.1%` (`+0.51` / `+0.04 pp`) | `1.0` | `3.0` |
| `pl` | `1.76 MB` | `1.10 MB` (`5,263`) | `2.59 MB` | `1.837%` | `0.8108` / `0.5714` / `67.04%` (`62.5%`) | `71.28%` / `69.89%` | `73.3%` (`-2.02` / `-3.41 pp`) | `1.0` | `3.0` |
| `sv` | `1.27 MB` | `1.22 MB` (`5,798`) | `0.45 MB` | `0.503%` | `0.7022` / `0.6281` / `66.31%` (`64.4%`) | `65.65%` / `65.66%` | `66.8%` (`-1.15` / `-1.14 pp`) | `1.5` | `3.0` |
| `ru` | `2.69 MB` | `1.65 MB` (`7,850`) | `4.56 MB` | `0.478%` | `0.8413` / `0.5699` / `67.95%` (`52.5%`) | `66.67%` / `67.47%` | `68.7%` (`-2.03` / `-1.23 pp`) | `1.0` | `3.0` |
| `uk` | `1.13 MB` | `1.09 MB` (`5,214`) | `0.48 MB` | `0.372%` | `0.7200` / `0.7826` / `75.00%` (`69.0%`) | `76.06%` / `75.00%` | `78.0%` (`-1.94` / `-3.00 pp`) | `1.0` | `2.5` |

Across all 13 gold evaluation sets, `v9` moved macro `Ship EE` F1 from `61.51%` to `61.58%` (`+0.08 pp`) and macro `modeB L12` F1 from `64.58%` to `64.67%` (`+0.09 pp`). The French archive grew from `4.67 MB` to `5.93 MB` because preserving Latin diacritics kept distinct accented entries. On the noisy `en` test split (threshold `1.5`), `v9` `Ship EE` scored `P=0.2067`, `R=0.4051`, `F1=27.37%` (`ee=70.9%`), and `modeB@r2_th` scored `28.05%` (`+0.65 pp`) at `L12` and `27.66%` (`+0.26 pp`) with early exit versus `R2=27.4%`.

## Verification summary (`v9`)

- **Parity fixture (`56` rows):** `56/56` core+delta `EMB4` matches, `56/56` Stage 1 matches, and `56/56` phrase matches locally with `ai-edge-litert==2.4.1`, with `0` mismatches and `50.0%` neural early exit.
- **Real-book smoke suite ([eval/real_book_smoke.json](eval/real_book_smoke.json), `22` cases across all 12 languages):** `22/22` passed, covering semicolon clause narrowing, curly apostrophes, English `V + GAP` slots, verb homographs, blocked negative controls, PT/CA/ES enclitics, Polish acutes, and Cyrillic combining stress marks.
- **Deterministic archive checks:** `verify_tar_archive` rejects hidden files, macOS `._*` AppleDouble entries, nested paths, symlinks, and missing or extra members.
- **Host CPU latency on neural rows (XNNPACK, `ai-edge-litert==2.4.1`):** `14.54 ms` p50 and `15.30 ms` p95 on the `56`-row fixture.
- **FP32 to modular LiteRT parity (`134` `dev_gen` candidates):** `pearson_r_12 = 0.98753`, `pearson_r_4 = 0.99005`, `mae_12 = 0.3984`.

Run unit tests and syntax checks:

```sh
python3 -m pip install numpy==2.5.5
python3 -m unittest discover -s tests -v
python3 -m py_compile train/*.py tool/*.py
shellcheck tool/publish-model-pack.sh
```

Verify unpacked modular `v9` release directories without PyTorch (pinned CI environment `ai-edge-litert==2.4.1 numpy==2.5.5`):

```sh
python3 tool/verify-release-pack.py \
  --base-dir path/to/base \
  --langs-dir path/to/lang \
  --fixture path/to/parity_fixture.json \
  --base-archive path/to/contauri-mwe-base-v9.tar.gz \
  --lang-archives-dir path/to/archives \
  --version v9 \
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
5. **Semicolon clause narrowing.** When a sentence contains `;`, narrow MWE scoring to the `;`-delimited clause containing the tapped word using `clause_slice_for` in [train/stage1_matcher.py](train/stage1_matcher.py). Keep the full sentence for UI display. On the 57 semicolon sentences in the 13 gold sets, this lifted F1 from `43.64%` to `47.46%` (`+3.82 pp`), and lifted `"given up"` in the regression sentence from `+0.61` to `+3.39` logits.

## End-to-end reproduction

Run these steps in order to build, train, calibrate, package, verify, and publish a release:

```sh
python3 train/build_lexicon.py ...
python3 train/clean_stage1.py ...
python3 train/train_v4.py \
  --train-jsonl data/train.jsonl \
  --dev-gen-jsonl data/dev_gen.jsonl \
  --dev-teacher-jsonl data/dev_teacher.jsonl \
  --vocab-ids data/vocab_ids.json \
  --out-dir checkpoints/mwe-v9
python3 train/export_modular_v4.py ...
python3 train/calibrate_thresholds.py \
  --base-dir build/base \
  --langs-dir build/lang \
  --eval-dir data/eval \
  --out-thresholds config/thresholds.json
python3 train/export_pack.py \
  --version v9 \
  --modular-dir build \
  --source-fixture data/source_fixture.json \
  --out-dir dist/v9
python3 tool/verify-release-pack.py \
  --base-dir build/base \
  --langs-dir build/lang \
  --fixture dist/v9/parity_fixture.json \
  --base-archive dist/v9/contauri-mwe-base-v9.tar.gz \
  --lang-archives-dir dist/v9 \
  --version v9 \
  --check-thresholds config/thresholds.json \
  --smoke-suite eval/real_book_smoke.json \
  --strict-parity \
  --max-mismatches 0
bash tool/publish-model-pack.sh v9 dist/v9
```

`train/export_pack.py` writes deterministic `.tar.gz` archives with `mtime=0`, normalized permissions, and zero OS metadata entries.

## Design notes and lessons learned

- **Separate candidate generation from scoring.** Splitting deterministic Stage 1 (`MWE1`) from a shared 12-layer encoder with `L4` early exit kept CPU latency around `14.5 ms` and allowed `v9` lexicon fixes across 12 languages with zero neural retraining.
- **Core plus delta INT4 embeddings cut download size.** Keeping shared tokens in `emb_core.bin` and per-language INT4 blockwise-32 deltas in `emb.bin` reduces each language pack to `1.13-5.93 MB` while staying within `-2.03` to `+1.61 pp` of full FP32 `L12` F1.
- **Aggregate F1 hides reader-facing bugs.** `v9` raised English gold F1 by only `+0.07 pp`, yet real-book taps such as `"given up"`, `"took it for granted"`, `"gone out of his way"`, and `"couldn't help"` went from broken to detected. Every real-book miss belongs in [eval/real_book_smoke.json](eval/real_book_smoke.json).
- **Never truncate parity fixtures.** Truncating long rows at 48 tokens masks Python-to-Kotlin alignment differences. Keep full surface tokens in `parity_fixture.json`.

## License and data attribution

Code in this repository uses the Apache License 2.0 ([LICENSE](LICENSE)). Training and Stage 1 lexicon data come from commercial-safe subsets of PARSEME (CC BY 4.0), Universal Dependencies (CC BY 4.0, CC BY-SA 4.0, CC BY-SA 3.0), Wiktionary via Kaikki (CC BY-SA 4.0), Tatoeba (CC BY 2.0 FR), Wikipedia (CC BY-SA 4.0), and `jhu-clsp/mmBERT-small` (Apache-2.0).
