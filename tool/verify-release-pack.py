#!/usr/bin/env python3
"""Verify a packaged INT8 LiteRT fixed-phrase model pack without importing PyTorch.

Checks required files, archive size, MBPE v1 binary header/table bounds, thresholds schema,
CPU latency, and 23-row parity against parity_fixture.json.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter

SEQ_LEN = 80
MAX_WORDS = 48
REQUIRED_FILES = ("mwe_student_int8.tflite", "mwe_bpe.bin", "thresholds.json")
MBPE_MAGIC = b"MBPE"
MBPE_HEADER_BYTES = 20
BYTES_PER_INT = 4
INTS_PER_MERGE = 3


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def verify_mbpe_binary(path: Path) -> dict[str, int]:
    raw = path.read_bytes()
    if len(raw) < MBPE_HEADER_BYTES:
        raise ValueError(f"Truncated MBPE header: {len(raw)} bytes")
    if raw[:4] != MBPE_MAGIC:
        raise ValueError(f"Invalid MBPE magic: {raw[:4]!r}")
    version, vocab_count, merge_count, pool_bytes = struct.unpack_from("<IIII", raw, 4)
    if version != 1:
        raise ValueError(f"Unsupported MBPE version: {version}")
    if vocab_count <= 0 or merge_count < 0 or pool_bytes < 0:
        raise ValueError(
            f"Invalid MBPE header counts: vocab={vocab_count} merges={merge_count} pool={pool_bytes}"
        )
    offsets_start = MBPE_HEADER_BYTES + pool_bytes
    merges_start = offsets_start + (vocab_count + 1) * BYTES_PER_INT
    expected_size = merges_start + merge_count * INTS_PER_MERGE * BYTES_PER_INT
    if len(raw) < expected_size:
        raise ValueError(
            f"Truncated MBPE payload: expected at least {expected_size} bytes, got {len(raw)}"
        )
    prev_offset = struct.unpack_from("<I", raw, offsets_start)[0]
    if prev_offset > pool_bytes:
        raise ValueError(f"Invalid MBPE initial offset: {prev_offset}")
    for token_id in range(vocab_count):
        next_offset = struct.unpack_from("<I", raw, offsets_start + (token_id + 1) * BYTES_PER_INT)[0]
        if next_offset < prev_offset or next_offset > pool_bytes:
            raise ValueError(
                f"Invalid MBPE offset range at token {token_id}: {prev_offset}..{next_offset}"
            )
        prev_offset = next_offset
    return {
        "bytes": len(raw),
        "vocabCount": vocab_count,
        "mergeCount": merge_count,
        "poolBytes": pool_bytes,
    }


def decode_fixed_phrases(
    tok_probs: list[float],
    pair_probs: list[list[float]],
    token_ids: list[int],
    tok_thresh: float,
    pair_thresh: float,
    max_len: int = 8,
) -> list[list[int]]:
    n = len(tok_probs)
    if n < 2:
        return []
    soft_thresh = tok_thresh * 0.8
    edges: list[tuple[float, int, int]] = []
    for i in range(n):
        if tok_probs[i] < soft_thresh:
            continue
        for j in range(i + 1, n):
            if tok_probs[j] < soft_thresh:
                continue
            if tok_probs[i] < tok_thresh and tok_probs[j] < tok_thresh:
                continue
            p_ij = pair_probs[i][j]
            if p_ij >= pair_thresh:
                edges.append((p_ij, i, j))
    if not edges:
        return []

    edges.sort(key=lambda x: x[0], reverse=True)
    parent = list(range(n))
    members: dict[int, list[int]] = {idx: [idx] for idx in range(n)}
    min_cross_thresh = pair_thresh * 0.70

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for _, i, j in edges:
        ri, rj = find(i), find(j)
        if ri == rj:
            continue
        group_a = members[ri]
        group_b = members[rj]
        if len(group_a) + len(group_b) > max_len:
            continue
        cross_probs = [
            pair_probs[a][b] if a < b else pair_probs[b][a]
            for a in group_a
            for b in group_b
        ]
        if min(cross_probs) < min_cross_thresh:
            continue
        if (sum(cross_probs) / len(cross_probs)) < pair_thresh:
            continue
        parent[rj] = ri
        group_a.extend(group_b)
        del members[rj]

    out = [
        sorted(token_ids[idx] for idx in grp)
        for grp in members.values()
        if len(grp) >= 2
    ]
    out.sort()
    return out


def resolve_tensors(interpreter: Interpreter) -> tuple[int, int, int, int, int]:
    in_details = interpreter.get_input_details()
    out_details = interpreter.get_output_details()
    if len(in_details) != 3 or len(out_details) != 2:
        raise ValueError(
            f"Unexpected tensor counts: inputs={len(in_details)} outputs={len(out_details)}"
        )
    ids_idx = attn_idx = pool_idx = -1
    for idx, detail in enumerate(in_details):
        shape = [int(v) for v in detail["shape"]]
        if shape == [1, MAX_WORDS, SEQ_LEN]:
            pool_idx = detail["index"]
        elif shape == [1, SEQ_LEN]:
            # serving_default_args_0 is input_ids, args_1 is attention_mask
            if "args_0" in detail["name"] or ids_idx == -1:
                if ids_idx != -1 and "args_0" in detail["name"]:
                    attn_idx = ids_idx
                ids_idx = detail["index"]
            else:
                attn_idx = detail["index"]
    if -1 in (ids_idx, attn_idx, pool_idx):
        raise ValueError(f"Could not map input tensors: {in_details}")
    tok_idx = pair_idx = -1
    for detail in out_details:
        shape = [int(v) for v in detail["shape"]]
        if shape == [1, MAX_WORDS, 2]:
            tok_idx = detail["index"]
        elif shape == [1, MAX_WORDS, MAX_WORDS]:
            pair_idx = detail["index"]
    if -1 in (tok_idx, pair_idx):
        raise ValueError(f"Could not map output tensors: {out_details}")
    return ids_idx, attn_idx, pool_idx, tok_idx, pair_idx


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify an MWE LiteRT release pack")
    parser.add_argument("--assets-dir", required=True, type=Path)
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--max-archive-mb", type=float, default=95.0)
    parser.add_argument("--check-thresholds", type=Path)
    parser.add_argument("--strict-parity", action="store_true")
    parser.add_argument("--max-f1-mismatches", type=int, default=0)
    parser.add_argument("--write-metrics", type=Path)
    args = parser.parse_args()

    for name in REQUIRED_FILES:
        file_path = args.assets_dir / name
        if not file_path.is_file() or file_path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty asset: {file_path}")

    archive_mb = None
    if args.archive is not None:
        if not args.archive.is_file():
            raise FileNotFoundError(f"Archive not found: {args.archive}")
        archive_mb = args.archive.stat().st_size / (1024 * 1024)
        if archive_mb > args.max_archive_mb:
            raise ValueError(
                f"Archive size {archive_mb:.2f} MB exceeds limit {args.max_archive_mb:.2f} MB"
            )

    thresholds_path = args.assets_dir / "thresholds.json"
    thresholds = json.loads(thresholds_path.read_text(encoding="utf-8"))
    if args.check_thresholds is not None:
        expected_thresh = json.loads(args.check_thresholds.read_text(encoding="utf-8"))
        if thresholds != expected_thresh:
            raise ValueError(
                f"Pack thresholds.json does not match {args.check_thresholds}"
            )

    mbpe_info = verify_mbpe_binary(args.assets_dir / "mwe_bpe.bin")
    model_path = args.assets_dir / "mwe_student_int8.tflite"
    fixture_rows = json.loads(args.fixture.read_text(encoding="utf-8"))
    if not fixture_rows:
        raise ValueError("Parity fixture is empty")

    interpreter = Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    ids_idx, attn_idx, pool_idx, tok_idx, pair_idx = resolve_tensors(interpreter)

    hp_matches = 0
    f1_matches = 0
    mismatches: list[dict[str, object]] = []
    latencies_ms: list[float] = []

    for row in fixture_rows:
        input_ids = np.asarray([row["input_ids"]], dtype=np.int32)
        attention_mask = np.asarray([row["attention_mask"]], dtype=np.int32)
        word_spans = row["word_spans"]
        kept_ids = [int(x) for x in row["kept_token_ids"]]
        word_pool = np.zeros((1, MAX_WORDS, SEQ_LEN), dtype=np.float32)
        for pos, span in enumerate(word_spans[:MAX_WORDS]):
            start, end = int(span[0]), int(span[1])
            if end > start:
                word_pool[0, pos, start:end] = 1.0 / (end - start)

        t0 = time.perf_counter()
        interpreter.set_tensor(ids_idx, input_ids)
        interpreter.set_tensor(attn_idx, attention_mask)
        interpreter.set_tensor(pool_idx, word_pool)
        interpreter.invoke()
        tok_logits = interpreter.get_tensor(tok_idx)[0]
        pair_logits = interpreter.get_tensor(pair_idx)[0]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        n = len(kept_ids)
        tok_probs = sigmoid(tok_logits[:n, 0]).tolist()
        pair_probs = sigmoid(pair_logits[:n, :n]).tolist()

        thresh_key = row["thresh_key"]
        lang_cfg = thresholds["per_lang"][thresh_key]
        hp_tok, hp_pair = float(lang_cfg["hp"][0]), float(lang_cfg["hp"][1])
        f1_tok, f1_pair = float(lang_cfg["f1"][0]), float(lang_cfg["f1"][1])
        actual_hp = decode_fixed_phrases(tok_probs, pair_probs, kept_ids, hp_tok, hp_pair)
        actual_f1 = decode_fixed_phrases(tok_probs, pair_probs, kept_ids, f1_tok, f1_pair)
        expected_hp = [sorted(int(x) for x in sp) for sp in row["phrases"]]
        expected_f1 = [sorted(int(x) for x in sp) for sp in row["f1_phrases"]]

        if actual_hp == expected_hp:
            hp_matches += 1
        else:
            mismatches.append(
                {
                    "mode": "hp",
                    "lang": row["lang"],
                    "expected": expected_hp,
                    "actual": actual_hp,
                    "text": row["text"],
                }
            )
        if actual_f1 == expected_f1:
            f1_matches += 1
        else:
            mismatches.append(
                {
                    "mode": "f1",
                    "lang": row["lang"],
                    "expected": expected_f1,
                    "actual": actual_f1,
                    "text": row["text"],
                }
            )

    sorted_ms = sorted(latencies_ms)
    p50_ms = sorted_ms[len(sorted_ms) // 2]
    p95_idx = min(len(sorted_ms) - 1, math.ceil(0.95 * len(sorted_ms)) - 1)
    p95_ms = sorted_ms[p95_idx]

    metrics = {
        "totalRows": len(fixture_rows),
        "hpMatches": hp_matches,
        "f1Matches": f1_matches,
        "mismatchCount": len(mismatches),
        "archiveMb": round(archive_mb, 2) if archive_mb is not None else None,
        "modelMb": round(model_path.stat().st_size / (1024 * 1024), 2),
        "mbpe": mbpe_info,
        "sentenceP50Ms": round(p50_ms, 2),
        "sentenceP95Ms": round(p95_ms, 2),
        "sentenceMeanMs": round(sum(latencies_ms) / len(latencies_ms), 2),
        "mismatches": mismatches,
    }
    print(json.dumps(metrics, indent=2))

    if args.write_metrics is not None:
        args.write_metrics.parent.mkdir(parents=True, exist_ok=True)
        args.write_metrics.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    hp_mismatches = [m for m in mismatches if m["mode"] == "hp"]
    f1_mismatches = [m for m in mismatches if m["mode"] == "f1"]
    if args.strict_parity and (hp_mismatches or len(f1_mismatches) > args.max_f1_mismatches):
        print(
            f"FAIL: {len(hp_mismatches)} HP and {len(f1_mismatches)} F1 parity mismatch(es) "
            f"(max allowed F1: {args.max_f1_mismatches})",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
