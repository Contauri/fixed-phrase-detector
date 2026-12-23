#!/usr/bin/env python3
"""Compile MBPE v1 mwe_bpe.bin into mmap-friendly MBPE v2 with a sorted merge table.

MBPE v2 binary layout (little-endian):
  Header (24 bytes, <4sIIIII):
    0..4   magic = b"MBPE"
    4..8   version = 2
    8..12  vocab_count (u32)
    12..16 merge_count (u32)
    16..20 pool_bytes (u32)
    20..24 merges_off (u32, 4-byte aligned)

  String pool (pool_bytes bytes) at offset 24.
  Offsets table ((vocab_count + 1) * 4 bytes) at offset 24 + pool_bytes.
  Optional 0..3 bytes zero padding up to merges_off.
  Sorted merge table (merge_count * 16 bytes) at merges_off:
    Strictly ascending by (left_id << 32) | right_id.
    Each row (<IIII): left_id, right_id, rank, merged_id.
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

MBPE_MAGIC = b"MBPE"
MBPE_V1_HEADER_BYTES = 20
MBPE_V2_HEADER_BYTES = 24
MBPE_V2_HEADER_FMT = "<4sIIIII"
MBPE_V2_MERGE_BYTES = 16


def compile_mbpe_v2_bytes(v1_bytes: bytes) -> bytes:
    """Convert MBPE v1 bytes into MBPE v2 bytes with merges sorted by (left_id, right_id)."""
    if len(v1_bytes) < MBPE_V1_HEADER_BYTES or v1_bytes[:4] != MBPE_MAGIC:
        raise ValueError("Invalid MBPE v1 magic header")
    version, vocab_count, merge_count, pool_bytes = struct.unpack_from("<IIII", v1_bytes, 4)
    if version != 1:
        raise ValueError(f"Expected MBPE v1 input, got version {version}")
    pool_start = MBPE_V1_HEADER_BYTES
    offsets_start = pool_start + pool_bytes
    merges_start = offsets_start + (vocab_count + 1) * 4
    expected = merges_start + merge_count * 12
    if len(v1_bytes) < expected:
        raise ValueError(f"Truncated MBPE v1 payload: {len(v1_bytes)} < {expected}")

    pool = v1_bytes[pool_start : pool_start + pool_bytes]
    offsets = v1_bytes[offsets_start : offsets_start + (vocab_count + 1) * 4]

    merges: list[tuple[int, int, int, int]] = []
    for rank in range(merge_count):
        l_id, r_id, m_id = struct.unpack_from("<III", v1_bytes, merges_start + rank * 12)
        merges.append((l_id, r_id, rank, m_id))
    merges.sort(key=lambda row: (row[0], row[1]))

    # Verify strictly ascending (left_id, right_id) keys for binary search.
    for i in range(1, len(merges)):
        prev_key = (merges[i - 1][0], merges[i - 1][1])
        cur_key = (merges[i][0], merges[i][1])
        if cur_key <= prev_key:
            raise ValueError(f"Duplicate or unsorted MBPE merge pair at {i}: {prev_key} >= {cur_key}")

    merges_off = MBPE_V2_HEADER_BYTES + pool_bytes + (vocab_count + 1) * 4
    pad = (4 - (merges_off % 4)) % 4
    merges_off += pad

    header = struct.pack(
        MBPE_V2_HEADER_FMT,
        MBPE_MAGIC,
        2,
        vocab_count,
        merge_count,
        pool_bytes,
        merges_off,
    )
    merge_buf = bytearray(merge_count * MBPE_V2_MERGE_BYTES)
    for i, (l_id, r_id, rank, m_id) in enumerate(merges):
        struct.pack_into("<IIII", merge_buf, i * MBPE_V2_MERGE_BYTES, l_id, r_id, rank, m_id)

    return header + pool + offsets + (b"\x00" * pad) + bytes(merge_buf)


def verify_mbpe_v2_bytes(raw: bytes) -> dict[str, int]:
    """Validate MBPE v2 header, string offsets, and strictly ascending merge keys."""
    if len(raw) < MBPE_V2_HEADER_BYTES or raw[:4] != MBPE_MAGIC:
        raise ValueError("Invalid MBPE v2 header")
    _, version, vocab_count, merge_count, pool_bytes, merges_off = struct.unpack_from(
        MBPE_V2_HEADER_FMT, raw, 0
    )
    if version != 2 or vocab_count <= 0 or merge_count < 0 or pool_bytes < 0:
        raise ValueError(f"Invalid MBPE v2 header values: v={version} vocab={vocab_count} merges={merge_count}")
    offsets_start = MBPE_V2_HEADER_BYTES + pool_bytes
    offsets_end = offsets_start + (vocab_count + 1) * 4
    if merges_off < offsets_end or merges_off % 4 != 0:
        raise ValueError(f"Invalid MBPE v2 merges_off={merges_off} (offsets_end={offsets_end})")
    expected_size = merges_off + merge_count * MBPE_V2_MERGE_BYTES
    if len(raw) < expected_size:
        raise ValueError(f"Truncated MBPE v2 payload: {len(raw)} < {expected_size}")
    prev = struct.unpack_from("<I", raw, offsets_start)[0]
    if prev > pool_bytes:
        raise ValueError(f"Invalid MBPE v2 initial offset: {prev}")
    for tid in range(vocab_count):
        nxt = struct.unpack_from("<I", raw, offsets_start + (tid + 1) * 4)[0]
        if nxt < prev or nxt > pool_bytes:
            raise ValueError(f"Invalid MBPE v2 offset at {tid}: {prev}..{nxt}")
        prev = nxt
    prev_key = -1
    for i in range(merge_count):
        l_id, r_id, _rank, m_id = struct.unpack_from("<IIII", raw, merges_off + i * MBPE_V2_MERGE_BYTES)
        key = (l_id << 32) | r_id
        if key <= prev_key:
            raise ValueError(f"MBPE v2 merges not strictly ascending at {i}")
        if l_id >= vocab_count or r_id >= vocab_count or m_id >= vocab_count:
            raise ValueError(f"MBPE v2 merge token ID out of range at {i}: ({l_id}, {r_id}) -> {m_id}")
        prev_key = key
    return {"bytes": len(raw), "version": 2, "vocabCount": vocab_count, "mergeCount": merge_count}


def main() -> int:
    parser = argparse.ArgumentParser(description="Compile MBPE v1 into mmap-friendly MBPE v2")
    parser.add_argument("--in", dest="in_path", required=True, type=Path)
    parser.add_argument("--out", dest="out_path", required=True, type=Path)
    args = parser.parse_args()

    out_bytes = compile_mbpe_v2_bytes(args.in_path.read_bytes())
    info = verify_mbpe_v2_bytes(out_bytes)
    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    args.out_path.write_bytes(out_bytes)
    print(f"Compiled MBPE v2: {args.out_path} ({info['bytes'] / (1024 * 1024):.2f} MB, vocab={info['vocabCount']}, merges={info['mergeCount']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
