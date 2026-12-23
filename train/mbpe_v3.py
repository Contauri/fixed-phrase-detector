#!/usr/bin/env python3
"""Compile MBPE v1 or v2 mwe_bpe.bin into slim columnar mmap-friendly MBPE v3.

MBPE v3 binary layout (little-endian):
  Header (28 bytes, <4sIIIIII):
    0..4   magic = b"MBPE"
    4..8   version = 3
    8..12  vocab_count (u32, original id bound <= 262144)
    12..16 entry_count (u32, kept single-codepoint UTF-8 + <0xXX> byte tokens)
    16..20 merge_count (u32, <= 4194304)
    20..24 pool_bytes (u32)
    24..28 merges_off (u32, 4-byte aligned)

  String pool (pool_bytes bytes) at offset 28, zero-padded to 4-byte alignment -> entries_off.
  Vocab entry IDs: entry_count * 4 bytes (<I original token ids < vocab_count).
  Vocab entry offsets: (entry_count + 1) * 4 bytes (<I, non-decreasing in 0..pool_bytes).
  Zero-padded to 4-byte alignment -> merges_off.
  Columnar sorted merges:
    keys5 at merges_off: merge_count * 5 bytes (u40 LE: (left_id << 18) | right_id), strictly ascending.
    vals5 at merges_off + merge_count * 5: merge_count * 5 bytes (u40 LE: (rank << 18) | merged_id).
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

MBPE_MAGIC = b"MBPE"
MBPE_V1_HEADER_BYTES = 20
MBPE_V2_HEADER_BYTES = 24
MBPE_V3_HEADER_BYTES = 28
MBPE_V3_HEADER_FMT = "<4sIIIIII"
MAX_VOCAB_ID_BOUND = 1 << 18  # 262,144
MAX_MERGE_COUNT = 1 << 22  # 4,194,304
ID_BITS = 18
ID_MASK = (1 << ID_BITS) - 1
KEY_BYTES = 5
VAL_BYTES = 5


def _align4(offset: int) -> int:
    return (offset + 3) & ~3


def _is_single_codepoint_utf8(b: bytes) -> bool:
    if not (1 <= len(b) <= 4):
        return False
    try:
        return len(b.decode("utf-8")) == 1
    except UnicodeDecodeError:
        return False


_HEX_UPPER = frozenset(b"0123456789ABCDEF")


def _is_byte_token(b: bytes) -> bool:
    return (
        len(b) == 6
        and b[:3] == b"<0x"
        and b[5:6] == b">"
        and b[3] in _HEX_UPPER
        and b[4] in _HEX_UPPER
    )


def read_mbpe_vocab_strings(raw: bytes) -> list[str]:
    """Read full vocab string list from MBPE v1 or v2 (or sparse placeholder list for v3)."""
    if len(raw) < 8 or raw[:4] != MBPE_MAGIC:
        raise ValueError("Invalid MBPE magic header")
    version = struct.unpack_from("<I", raw, 4)[0]
    if version in (1, 2):
        hdr = MBPE_V1_HEADER_BYTES if version == 1 else MBPE_V2_HEADER_BYTES
        vocab_count, _merge_count, pool_bytes = struct.unpack_from("<III", raw, 8)
        offsets_start = hdr + pool_bytes
        out: list[str] = []
        prev = struct.unpack_from("<I", raw, offsets_start)[0]
        for tid in range(vocab_count):
            nxt = struct.unpack_from("<I", raw, offsets_start + (tid + 1) * 4)[0]
            out.append(raw[hdr + prev : hdr + nxt].decode("utf-8", errors="ignore"))
            prev = nxt
        return out
    if version == 3:
        _, _, vocab_count, entry_count, _merge_count, pool_bytes, _merges_off = struct.unpack_from(
            MBPE_V3_HEADER_FMT, raw, 0
        )
        out = [""] * vocab_count
        entries_off = _align4(MBPE_V3_HEADER_BYTES + pool_bytes)
        offsets_off = entries_off + entry_count * 4
        prev = struct.unpack_from("<I", raw, offsets_off)[0]
        for i in range(entry_count):
            tid = struct.unpack_from("<I", raw, entries_off + i * 4)[0]
            nxt = struct.unpack_from("<I", raw, offsets_off + (i + 1) * 4)[0]
            out[tid] = raw[MBPE_V3_HEADER_BYTES + prev : MBPE_V3_HEADER_BYTES + nxt].decode(
                "utf-8", errors="ignore"
            )
            prev = nxt
        return out
    raise ValueError(f"Unsupported MBPE version: {version}")


def compile_mbpe_v3_bytes(src_bytes: bytes) -> bytes:
    """Convert MBPE v1 or v2 bytes into slim columnar MBPE v3 bytes."""
    if len(src_bytes) < MBPE_V1_HEADER_BYTES or src_bytes[:4] != MBPE_MAGIC:
        raise ValueError("Invalid MBPE magic header")
    version = struct.unpack_from("<I", src_bytes, 4)[0]
    if version == 3:
        verify_mbpe_v3_bytes(src_bytes)
        return src_bytes
    if version not in (1, 2):
        raise ValueError(f"Expected MBPE v1, v2, or v3 input, got version {version}")

    if version == 1:
        _, _, vocab_count, merge_count, pool_bytes = struct.unpack_from("<4sIIII", src_bytes, 0)
        pool_start = MBPE_V1_HEADER_BYTES
        offsets_start = pool_start + pool_bytes
        merges_start = offsets_start + (vocab_count + 1) * 4
        expected = merges_start + merge_count * 12
    else:
        _, _, vocab_count, merge_count, pool_bytes, merges_start = struct.unpack_from(
            "<4sIIIII", src_bytes, 0
        )
        pool_start = MBPE_V2_HEADER_BYTES
        offsets_start = pool_start + pool_bytes
        expected = merges_start + merge_count * 16

    if len(src_bytes) < expected:
        raise ValueError(f"Truncated MBPE v{version} payload: {len(src_bytes)} < {expected}")
    if vocab_count <= 0 or vocab_count > MAX_VOCAB_ID_BOUND:
        raise ValueError(f"vocab_count {vocab_count} exceeds MBPE v3 18-bit bound ({MAX_VOCAB_ID_BOUND})")
    if merge_count < 0 or merge_count > MAX_MERGE_COUNT:
        raise ValueError(f"merge_count {merge_count} exceeds MBPE v3 22-bit bound ({MAX_MERGE_COUNT})")

    # Keep only single-codepoint UTF-8 tokens and <0xXX> byte fallback tokens.
    pool_buf = bytearray()
    entry_ids: list[int] = []
    entry_offsets: list[int] = [0]
    prev = struct.unpack_from("<I", src_bytes, offsets_start)[0]
    if prev > pool_bytes:
        raise ValueError(f"Invalid initial MBPE v{version} offset: {prev}")
    for tid in range(vocab_count):
        nxt = struct.unpack_from("<I", src_bytes, offsets_start + (tid + 1) * 4)[0]
        if nxt < prev or nxt > pool_bytes:
            raise ValueError(f"Invalid MBPE v{version} offset at {tid}: {prev}..{nxt} (pool={pool_bytes})")
        ln = nxt - prev
        if 1 <= ln <= 6:
            tok_bytes = src_bytes[pool_start + prev : pool_start + nxt]
            if _is_single_codepoint_utf8(tok_bytes) or _is_byte_token(tok_bytes):
                entry_ids.append(tid)
                pool_buf.extend(tok_bytes)
                entry_offsets.append(len(pool_buf))
        prev = nxt

    merges: list[tuple[int, int, int, int]] = []
    if version == 1:
        for rank in range(merge_count):
            l_id, r_id, m_id = struct.unpack_from("<III", src_bytes, merges_start + rank * 12)
            merges.append((l_id, r_id, rank, m_id))
    else:
        for i in range(merge_count):
            l_id, r_id, rank, m_id = struct.unpack_from("<IIII", src_bytes, merges_start + i * 16)
            merges.append((l_id, r_id, rank, m_id))

    merges.sort(key=lambda row: (row[0], row[1]))
    prev_key = -1
    keys5 = bytearray(merge_count * KEY_BYTES)
    vals5 = bytearray(merge_count * VAL_BYTES)
    for i, (l_id, r_id, rank, m_id) in enumerate(merges):
        if l_id >= vocab_count or r_id >= vocab_count or m_id >= vocab_count:
            raise ValueError(f"Merge token ID out of range at {i}: ({l_id}, {r_id}) -> {m_id}")
        if rank >= MAX_MERGE_COUNT:
            raise ValueError(f"Merge rank {rank} exceeds 22-bit bound at {i}")
        key = (l_id << ID_BITS) | r_id
        if key <= prev_key:
            raise ValueError(f"Duplicate or unsorted MBPE merge pair at {i}: {prev_key} >= {key}")
        prev_key = key
        val = (rank << ID_BITS) | m_id
        keys5[i * KEY_BYTES : (i + 1) * KEY_BYTES] = key.to_bytes(KEY_BYTES, "little")
        vals5[i * VAL_BYTES : (i + 1) * VAL_BYTES] = val.to_bytes(VAL_BYTES, "little")

    entry_count = len(entry_ids)
    new_pool_bytes = len(pool_buf)
    entries_off = _align4(MBPE_V3_HEADER_BYTES + new_pool_bytes)
    pad1 = entries_off - (MBPE_V3_HEADER_BYTES + new_pool_bytes)
    ids_bytes = struct.pack(f"<{entry_count}I", *entry_ids) if entry_count else b""
    offs_bytes = struct.pack(f"<{entry_count + 1}I", *entry_offsets)
    raw_merges_off = entries_off + len(ids_bytes) + len(offs_bytes)
    merges_off = _align4(raw_merges_off)
    pad2 = merges_off - raw_merges_off

    header = struct.pack(
        MBPE_V3_HEADER_FMT,
        MBPE_MAGIC,
        3,
        vocab_count,
        entry_count,
        merge_count,
        new_pool_bytes,
        merges_off,
    )
    out = header + bytes(pool_buf) + (b"\x00" * pad1) + ids_bytes + offs_bytes + (b"\x00" * pad2) + bytes(keys5) + bytes(vals5)
    verify_mbpe_v3_bytes(out)
    return out


def verify_mbpe_v3_bytes(raw: bytes) -> dict[str, int]:
    """Validate MBPE v3 header, sparse vocab table, and strictly ascending packed 5-byte merge keys."""
    if len(raw) < MBPE_V3_HEADER_BYTES or raw[:4] != MBPE_MAGIC:
        raise ValueError("Invalid MBPE v3 header")
    _, version, vocab_count, entry_count, merge_count, pool_bytes, merges_off = struct.unpack_from(
        MBPE_V3_HEADER_FMT, raw, 0
    )
    if version != 3:
        raise ValueError(f"Expected MBPE v3, got version {version}")
    if vocab_count <= 0 or vocab_count > MAX_VOCAB_ID_BOUND:
        raise ValueError(f"Invalid MBPE v3 vocab_count: {vocab_count}")
    if entry_count < 0 or entry_count > vocab_count:
        raise ValueError(f"Invalid MBPE v3 entry_count: {entry_count}")
    if merge_count < 0 or merge_count > MAX_MERGE_COUNT:
        raise ValueError(f"Invalid MBPE v3 merge_count: {merge_count}")
    entries_off = _align4(MBPE_V3_HEADER_BYTES + pool_bytes)
    entries_end = entries_off + entry_count * 4 + (entry_count + 1) * 4
    if merges_off % 4 != 0 or merges_off < entries_end:
        raise ValueError(f"Invalid MBPE v3 merges_off={merges_off} (entries_end={entries_end})")
    expected_size = merges_off + merge_count * (KEY_BYTES + VAL_BYTES)
    if len(raw) < expected_size:
        raise ValueError(f"Truncated MBPE v3 payload: {len(raw)} < {expected_size}")

    offsets_off = entries_off + entry_count * 4
    prev_off = struct.unpack_from("<I", raw, offsets_off)[0]
    if prev_off != 0:
        raise ValueError(f"Invalid MBPE v3 initial offset: {prev_off} (expected 0)")
    seen_ids: set[int] = set()
    for i in range(entry_count):
        tid = struct.unpack_from("<I", raw, entries_off + i * 4)[0]
        if tid >= vocab_count:
            raise ValueError(f"Invalid MBPE v3 entry token id at {i}: {tid} >= {vocab_count}")
        if tid in seen_ids:
            raise ValueError(f"Duplicate MBPE v3 entry token id at {i}: {tid}")
        seen_ids.add(tid)
        nxt_off = struct.unpack_from("<I", raw, offsets_off + (i + 1) * 4)[0]
        if nxt_off < prev_off or nxt_off > pool_bytes:
            raise ValueError(f"Invalid MBPE v3 offset at {i}: {prev_off}..{nxt_off}")
        tok_len = nxt_off - prev_off
        if not (1 <= tok_len <= 6):
            raise ValueError(f"Invalid MBPE v3 entry length at {i}: {tok_len} (expected 1..6)")
        tok_bytes = raw[MBPE_V3_HEADER_BYTES + prev_off : MBPE_V3_HEADER_BYTES + nxt_off]
        if not (_is_single_codepoint_utf8(tok_bytes) or _is_byte_token(tok_bytes)):
            raise ValueError(f"Invalid MBPE v3 entry bytes at {i} (tid={tid}): {tok_bytes!r}")
        prev_off = nxt_off

    vals_off = merges_off + merge_count * KEY_BYTES
    prev_key = -1
    for i in range(merge_count):
        k_off = merges_off + i * KEY_BYTES
        key = int.from_bytes(raw[k_off : k_off + KEY_BYTES], "little")
        if key <= prev_key:
            raise ValueError(f"MBPE v3 keys5 not strictly ascending at {i}: {prev_key} >= {key}")
        l_id = key >> ID_BITS
        r_id = key & ID_MASK
        v_off = vals_off + i * VAL_BYTES
        val = int.from_bytes(raw[v_off : v_off + VAL_BYTES], "little")
        rank = val >> ID_BITS
        m_id = val & ID_MASK
        if l_id >= vocab_count or r_id >= vocab_count or m_id >= vocab_count:
            raise ValueError(f"MBPE v3 merge token ID out of range at {i}: ({l_id}, {r_id}) -> {m_id}")
        if rank >= merge_count:
            raise ValueError(f"MBPE v3 merge rank out of range at {i}: {rank} >= {merge_count}")
        prev_key = key

    return {
        "bytes": len(raw),
        "version": 3,
        "vocabCount": vocab_count,
        "entryCount": entry_count,
        "mergeCount": merge_count,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compile MBPE v1/v2 into slim columnar mmap-friendly MBPE v3")
    parser.add_argument("--in", dest="in_path", required=True, type=Path)
    parser.add_argument("--out", dest="out_path", required=True, type=Path)
    args = parser.parse_args()

    out_bytes = compile_mbpe_v3_bytes(args.in_path.read_bytes())
    info = verify_mbpe_v3_bytes(out_bytes)
    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    args.out_path.write_bytes(out_bytes)
    print(
        f"Compiled MBPE v3: {args.out_path} ({info['bytes'] / (1024 * 1024):.2f} MB, "
        f"vocab={info['vocabCount']}, entries={info['entryCount']}, merges={info['mergeCount']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
