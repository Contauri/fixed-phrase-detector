# Step 6 Android LiteRT 2.5.0 integration and emulator probe report

- Date: 2026-12-21
- Module: `src/apps/compose/core/mwe` (Kotlin Multiplatform, Android `com.google.ai.edge.litert:litert:2.5.0`)
- Debug probe: `src/apps/compose/androidApp/src/debug/kotlin/app/contauri/MweProbeActivity.kt` (`debugImplementation(projects.core.mwe)`, guarded by `android.permission.DUMP`)
- Staged winner model: `ml/mwe/checkpoints/ship/mwe_student_int8.tflite` (Student `v2`, 88.46 MB, fixed `[1, 80]` int32 and `[1, 48, 80]` float32 inputs)
- Staged tokenizer: `mwe_bpe_vocab.txt` (2.70 MB raw, 1.27 MB gzip) and `mwe_bpe_merges.txt` (8.14 MB raw, 2.92 MB gzip), total 10.84 MB raw (4.19 MB gzip)

## Host JVM parity (`:core:mwe:testAndroidHostTest`)

- `FixedPhraseDecoderTest`: 3 tests passed (clique splitting, cohesive merge with discontinuous span detection, max length cap)
- `MweThresholdsTest`: 1 test passed (`en-US`, `pt_BR`, `nl`, unsupported `ja`)
- `GemmaBpeParityTest`: 2 tests passed
  - **23 of 23 (100.0%)** bit-exact `input_ids`, `attention_mask`, `kept_token_ids`, and `word_spans` parity across all 12 languages against Python HuggingFace `AutoTokenizer`
  - Multilingual `SurfaceTokenizer` test passed (`L'instal·lació`, `чём-нибудь`, `3.14`, `«hola»!`)
  - Note: PARSEME and UD evaluation fixtures store pre-tokenized contractions and `--` tokens, so `GemmaBpeParityTest` feeds `row.words` for BPE parity and tests `SurfaceTokenizer` directly

## Android emulator probe (`Pixel_10_API_37`, `arm64-v8a`, API 37.0, 4 GB RAM)

`Pixel_8a` (API 37.2 `ps16k` image) booted in a `RUNNING_LOCKED` state even after a cold boot, so the probe ran on `Pixel_10_API_37` (`RUNNING_UNLOCKED`).

| Metric                       |        Measured value | Notes                                                                                     |
| ---------------------------- | --------------------: | ----------------------------------------------------------------------------------------- |
| Best-F1 phrase parity        | **23 of 23 (100.0%)** | Exact match vs Python INT8 LiteRT                                                         |
| High-precision phrase parity |  **22 of 23 (95.7%)** | One borderline rounding diff on `sv`                                                      |
| Tokenizer cold load          |           36,611.8 ms | `Json.decodeFromString` across 836k lines plus boxed `HashMap<Pair<String, String>, Int>` |
| LiteRT model cold load       |            2,673.4 ms | `CompiledModel.create` on `Accelerator.CPU`                                               |
| PSS memory delta             |              193.1 MB | 116.7 MB before to 309.8 MB after (dominated by boxed BPE merge map)                      |
| Native heap delta            |               55.1 MB | LiteRT model runtime and buffers                                                          |
| Per-sentence latency p50     |              293.1 ms | 69 timed runs (3 passes over 23 rows), default CPU options                                |
| Per-sentence latency p95     |              451.7 ms | Mean 310.7 ms                                                                             |
| Simulated 20-sentence page   |            8,820.4 ms | Sequential single-model invocations on emulator CPU                                       |

### Borderline Swedish mismatch

- Sentence: `Bruttonationalprodukten (det totala värdet av vad ett land producerar i fråga om varor och tjänster) har ökat med 67 proc åren 1958-1968 i EEC, med 58 proc. i USA.`
- Expected (Python `ai_edge_litert 2.4.1`, macOS): `[[12, 13]]` (`i fråga`)
- Actual (Android `litert 2.5.0`, `arm64-v8a`): `[]`
- Margin: Python INT8 scored `tok[11]=0.987838`, `tok[12]=0.989122`, and `pair[11, 12]=0.982378` against `sv` HP `pair_thresh=0.982014` (`+0.000364`, normal cross-runtime FP rounding)

## Engineering follow-ups before shipping in the reader

1. Replace the JSON-escaped text tokenizer loader (`mwe_bpe_vocab.txt` and `mwe_bpe_merges.txt`) with a compact flat binary format (or pre-packed byte array) to cut cold load from `36.6 s` to under `200 ms` and shrink JVM heap overhead sharply.
2. Benchmark real phone latency (for example Galaxy S9 and Pixel) with explicit `CpuOptions.numThreads` and `Accelerator.GPU` options, since the emulator ran default CPU options under host emulation.
3. Tune the Spanish (`es`) high-precision threshold before release: at `tok=0.991` (`100.0%` on 3 of 42 test phrases), Student `v2` emitted `0` highlights across `1,200` unseen natural Spanish sentences.
4. Keep `:core:mwe` as `debugImplementation` until the binary tokenizer, real-device speed target, and reader highlight UX land behind a feature flag.
