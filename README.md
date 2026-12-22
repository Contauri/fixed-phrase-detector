# Contauri fixed-phrase detector

This repository holds the 12-language on-device fixed-phrase (multiword expression) detector used by Contauri (`en`, `es`, `ca`, `fr`, `de`, `it`, `pt`, `nl`, `pl`, `sv`, `ru`, `uk`).

## Architecture

`UnifiedMweV4` runs a single-pass shared encoder (`jhu-clsp/mmBERT-small`, 12 layers, `SEQ_LEN=64`, balanced 64,000-token vocabulary) paired with a flat memory-mapped Stage 1 lexicon (`MWE1` v1):

1. **Stage 1 lexicon (`mwe_stage1.bin`, `MWE1` v1).** Self-contained per-language binary slices compiled from pruned Wiktionary/Kaikki dumps and core idiom lists. Android maps only the active book's language slice with zero JSON parsing. Supports contiguous tries, English slot templates, separable/particle verb frames, reflexive verb frames, flexible 2-3 token frames, Slavic allomorphs, Romance enclitic infinitives, and `l'/s'/m'/t'` clitic stripping.
2. **Split LiteRT early-exit cascade (`emb4_b32_bb8`).**
   - `mwe_v4_L0_L4_emb4bb8.tflite` (`22.35 MB` raw): INT4 blockwise-32 embeddings plus INT8 layers 0-3 and the `L4` dual head.
   - `mwe_v4_L4_L12_int8.tflite` (`15.79 MB` raw): INT8 layers 4-11 and the `L12` dual head.
   - Sentences whose `L4` candidate logits clear `|logit| >= 2.5` (and whose non-Stage-1 open-vocab token probability stays below `0.25` when `use_ov` is enabled) exit at layer 4 (`45.0%` early exit rate).
3. **Dual heads and calibrated fusion.** Each head outputs parallel Stage 1 multi-span verifier logits and open-vocab token/pair logits. Per-language thresholds in [config/thresholds.json](config/thresholds.json) fuse Stage 1 hits, zero-leakage fast-path canonicals (`aa_b`), explicit active-learning blocklist flags (`bl_active`), and optional open-vocab fallback (`use_ov`).

## Pack contents (`v3`)

| File | Size | Purpose |
| --- | --- | --- |
| `mwe_v4_L0_L4_emb4bb8.tflite` | `22.35 MB` raw | Layers 0-3 plus `L4` exit head |
| `mwe_v4_L4_L12_int8.tflite` | `15.79 MB` raw | Layers 4-11 plus `L12` final head |
| `mwe_stage1.bin` | `28.32 MB` raw (`8.73 MB` gz) | 12-language `MWE1` v1 `mmap` Stage 1 lexicon |
| `mwe_bpe.bin` | `9.50 MB` raw | `MBPE` v1 binary tokenizer |
| `thresholds.json` | `< 1 KB` | Schema v4 per-language thresholds and early-exit gates |

Archive size (`contauri-mwe-model-v3.tar.gz`) is `45.79 MB`.

## Benchmark summary (`v3`)

- **FP32 to LiteRT parity:** `pearson_r_12 = 0.99716`, `pearson_r_4 = 0.99797`, `mae_12 = 0.3863`.
- **CPU latency (host XNNPACK):** `12.24 ms` p50 full single pass, `9.06 ms` weighted average with `L4` early exit (`45.0%` exit at `tau = 2.5`).
- **Real-book precision:** All 12 languages audited with Sonnet on frozen real-book corpora.

| Lang | Gold `modeB` F1 | `s1_th` | Yield (`hits/20s`) | Real-book precision (pooled / fresh) | `ov_th` |
| --- | --- | --- | --- | --- | --- |
| `en` | `75.3` (`en`: `27.4`) | `1.5` | `5.21` | `97.6%` (`j=250, u=3`) | Off |
| `es` | `66.2` | `1.0` | `5.46` | `95.8%` (`j=48`) | Off |
| `ca` | `64.6` | `2.0` | `3.58` | `97.4%` (`j=76`) / fresh `95.6%` | Off |
| `fr` | `50.5` | `1.5` | `5.58` | `97.2%` (`j=107`) / fresh `100.0%` | Off |
| `de` | `71.2` | `1.0` | `6.07` | `95.5%` (`j=269, u=7`) | Off |
| `it` | `68.6` | `1.5` | `4.51` | `96.2%` (`j=104`) / fresh `96.0%` | `3.0` |
| `pt` | `69.5` | `2.5` | `2.78` | `95.5%` (`j=67`) | Off |
| `nl` | `67.1` | `1.0` | `2.89` | `98.0%` (`j=50`) | `3.0` |
| `pl` | `73.3` | `1.0` | `2.80` | `98.0%` (`j=50`) | `3.0` |
| `sv` | `66.8` | `1.5` | `3.16` | `94.0%` (`j=83`) / fresh `95.9%` | `3.0` |
| `ru` | `68.7` | `1.0` | `3.59` | `98.0%` (`j=50`) | `3.0` |
| `uk` | `78.0` | `1.0` | `3.08` | `98.0%` (`j=152, u=0`) | `2.5` |

## Verification

Run unit tests, syntax checks, and shell checks:

```sh
python3 -m unittest discover -s tests -v
python3 -m py_compile train/*.py tool/*.py
shellcheck tool/publish-model-pack.sh
```

Verify a packaged release directory against its parity fixture without PyTorch:

```sh
python3 tool/verify-release-pack.py \
  --assets-dir path/to/assets \
  --fixture path/to/parity_fixture.json \
  --archive path/to/contauri-mwe-model-v3.tar.gz \
  --check-thresholds config/thresholds.json \
  --strict-parity
```

## License and data attribution

Code in this repository uses the Apache License 2.0 ([LICENSE](LICENSE)). Training and Stage 1 lexicon data come from commercial-safe subsets of PARSEME (CC BY 4.0), Universal Dependencies (CC BY 4.0, CC BY-SA 4.0, CC BY-SA 3.0), Wiktionary via Kaikki (CC BY-SA 4.0), Tatoeba (CC BY 2.0 FR), Wikipedia (CC BY-SA 4.0), and `jhu-clsp/mmBERT-small` (Apache-2.0).
