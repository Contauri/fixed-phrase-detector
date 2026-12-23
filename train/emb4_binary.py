#!/usr/bin/env python3
"""EMB4 v1 flat binary mmap INT4 blockwise-32 per-language embedding table.

Binary layout (little-endian):
  Header (32 bytes, <4sIIIIIII):
    0..4   magic = b"EMB4"
    4..8   version = 1
    8..12  vocab_count (u32)
    12..16 hidden_size (u32, multiple of block_size; 384 for mmBERT-small)
    16..20 block_size (u32; 32)
    20..24 unk_row_idx (u32, row index used when a token ID is absent)
    24..28 token_ids_off (u32; 32)
    28..32 data_off (u32; 32 + 4 * vocab_count)

  Token ID table (4 * vocab_count bytes):
    Strictly ascending u32 original 256k mmBERT-small token IDs.

  Row payload (vocab_count * row_bytes bytes):
    blocks_per_row = hidden_size // block_size
    block_bytes = 2 + (block_size // 2)  (18 bytes for block_size = 32)
    row_bytes = blocks_per_row * block_bytes  (216 bytes for H = 384, block_size = 32)
    Each block stores:
      - 2 bytes: IEEE-754 binary16 scale (little-endian)
      - block_size // 2 bytes: packed signed 4-bit nibbles q in [-8..7] stored as
        unsigned u = q + 8 in [0..15], byte[k] = u[2k] | (u[2k + 1] << 4)
"""

from __future__ import annotations

import bisect
import math
import struct
from pathlib import Path

EMB4_MAGIC = b"EMB4"
EMB4_VERSION = 1
EMB4_HEADER_BYTES = 32
EMB4_HEADER_FMT = "<4sIIIIIII"
DEFAULT_HIDDEN_SIZE = 384
DEFAULT_BLOCK_SIZE = 32
DEFAULT_UNK_TOKEN_ID = 3


def _float_to_f16_bits(val: float) -> int:
    return struct.unpack("<H", struct.pack("<e", float(val)))[0]


def _f16_bits_to_float(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0]


def _quantize_row_blockwise(row: list[float], hidden_size: int, block_size: int) -> bytes:
    out = bytearray((hidden_size // block_size) * (2 + block_size // 2))
    pos = 0
    for start in range(0, hidden_size, block_size):
        block = row[start : start + block_size]
        max_abs = 0.0
        for v in block:
            av = abs(v)
            if av > max_abs:
                max_abs = av
        if max_abs == 0.0:
            scale_bits = 0
            scale = 0.0
        else:
            raw_scale = max_abs / 7.0
            scale_bits = _float_to_f16_bits(raw_scale)
            scale = _f16_bits_to_float(scale_bits)
            if not math.isfinite(scale) or scale <= 0.0:
                # Fall back to smallest positive normal binary16 (2^-14).
                scale_bits = 0x0400
                scale = _f16_bits_to_float(scale_bits)
        struct.pack_into("<H", out, pos, scale_bits)
        pos += 2
        if scale == 0.0:
            for k in range(block_size // 2):
                out[pos + k] = 0x88  # both nibbles q=0 -> u=8
        else:
            inv_scale = 1.0 / scale
            for k in range(block_size // 2):
                q0 = int(round(block[2 * k] * inv_scale))
                q1 = int(round(block[2 * k + 1] * inv_scale))
                if q0 < -8:
                    q0 = -8
                elif q0 > 7:
                    q0 = 7
                if q1 < -8:
                    q1 = -8
                elif q1 > 7:
                    q1 = 7
                out[pos + k] = (q0 + 8) | ((q1 + 8) << 4)
        pos += block_size // 2
    return bytes(out)


def compile_emb4_bytes(
    token_ids: list[int],
    weights_fp32,
    unk_token_id: int = DEFAULT_UNK_TOKEN_ID,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> bytes:
    """Compile sorted token_ids and matching [vocab_count, hidden_size] float rows into EMB4 v1 bytes."""
    if not token_ids:
        raise ValueError("token_ids must be non-empty")
    vocab_count = len(token_ids)
    for i in range(1, vocab_count):
        if token_ids[i] <= token_ids[i - 1]:
            raise ValueError(f"token_ids must be strictly ascending at index {i}: {token_ids[i - 1]} >= {token_ids[i]}")
    if token_ids[0] < 0 or token_ids[-1] > 0xFFFFFFFF:
        raise ValueError("token_ids must fit in unsigned 32-bit integers")
    unk_row_idx = token_ids.index(unk_token_id)

    hidden_size = len(weights_fp32[0])
    if hidden_size <= 0 or hidden_size % block_size != 0 or block_size % 2 != 0:
        raise ValueError(f"Invalid hidden_size={hidden_size} or block_size={block_size}")
    if len(weights_fp32) != vocab_count:
        raise ValueError(f"weights row count {len(weights_fp32)} != token_ids len {vocab_count}")

    token_ids_off = EMB4_HEADER_BYTES
    data_off = token_ids_off + vocab_count * 4
    header = struct.pack(
        EMB4_HEADER_FMT,
        EMB4_MAGIC,
        EMB4_VERSION,
        vocab_count,
        hidden_size,
        block_size,
        unk_row_idx,
        token_ids_off,
        data_off,
    )
    id_bytes = struct.pack(f"<{vocab_count}I", *token_ids)

    blocks_per_row = hidden_size // block_size
    block_bytes = 2 + block_size // 2
    row_bytes = blocks_per_row * block_bytes

    # Fast vectorized path when numpy is available.
    try:
        import numpy as np

        arr = np.asarray(weights_fp32, dtype=np.float32)
        if arr.shape != (vocab_count, hidden_size):
            raise ValueError(f"Expected shape {(vocab_count, hidden_size)}, got {arr.shape}")
        wb = arr.reshape(vocab_count, blocks_per_row, block_size)
        max_abs = np.max(np.abs(wb), axis=-1)  # [V, B]
        scale_f16 = np.where(max_abs == 0.0, np.float16(0.0), (max_abs / 7.0).astype(np.float16))
        # Promote subnormal-to-zero nonzero blocks to smallest positive normal binary16 (2^-14).
        tiny_mask = (max_abs > 0.0) & (scale_f16 == np.float16(0.0))
        if np.any(tiny_mask):
            scale_f16 = np.where(tiny_mask, np.float16(2.0 ** -14), scale_f16)
        scale_f32 = scale_f16.astype(np.float32)
        safe_scale = np.where(scale_f32 > 0.0, scale_f32, 1.0)[..., None]
        q = np.rint(wb / safe_scale)
        q = np.clip(q, -8.0, 7.0).astype(np.int16)
        q = np.where(scale_f32[..., None] > 0.0, q, 0)
        u = (q + 8).astype(np.uint8)
        packed = (u[..., 0::2] | (u[..., 1::2] << 4))  # [V, B, block_size//2]

        payload = np.empty((vocab_count, blocks_per_row, block_bytes), dtype=np.uint8)
        payload[..., :2] = scale_f16.astype("<f2").view(np.uint8).reshape(vocab_count, blocks_per_row, 2)
        payload[..., 2:] = packed
        return header + id_bytes + payload.tobytes()
    except ImportError:
        chunks = [header, id_bytes]
        for i in range(vocab_count):
            row = [float(x) for x in weights_fp32[i]]
            chunks.append(_quantize_row_blockwise(row, hidden_size, block_size))
        total = b"".join(chunks)
        assert len(total) == data_off + vocab_count * row_bytes
        return total


def verify_emb4_bytes(raw: bytes) -> dict[str, int]:
    """Validate EMB4 v1 header, bounds, and strictly ascending token IDs."""
    if len(raw) < EMB4_HEADER_BYTES:
        raise ValueError(f"EMB4 too short: {len(raw)} bytes")
    magic, version, vocab_count, hidden_size, block_size, unk_row_idx, token_ids_off, data_off = struct.unpack_from(
        EMB4_HEADER_FMT, raw, 0
    )
    if magic != EMB4_MAGIC:
        raise ValueError(f"Invalid EMB4 magic: {magic!r}")
    if version != EMB4_VERSION:
        raise ValueError(f"Unsupported EMB4 version: {version}")
    if vocab_count <= 0:
        raise ValueError(f"Invalid EMB4 vocab_count: {vocab_count}")
    if hidden_size <= 0 or block_size <= 0 or hidden_size % block_size != 0 or block_size % 2 != 0:
        raise ValueError(f"Invalid EMB4 geometry: hidden={hidden_size} block={block_size}")
    if unk_row_idx >= vocab_count:
        raise ValueError(f"Invalid EMB4 unk_row_idx={unk_row_idx} for vocab_count={vocab_count}")
    if token_ids_off < EMB4_HEADER_BYTES:
        raise ValueError(f"Invalid EMB4 token_ids_off: {token_ids_off}")
    expected_data_off = token_ids_off + vocab_count * 4
    if data_off < expected_data_off:
        raise ValueError(f"Invalid EMB4 data_off: {data_off} < {expected_data_off}")

    row_bytes = (hidden_size // block_size) * (2 + block_size // 2)
    expected_size = data_off + vocab_count * row_bytes
    if len(raw) < expected_size:
        raise ValueError(f"Truncated EMB4 payload: {len(raw)} < {expected_size}")

    prev_id = -1
    for i in range(vocab_count):
        tid = struct.unpack_from("<I", raw, token_ids_off + i * 4)[0]
        if tid <= prev_id:
            raise ValueError(f"EMB4 token_ids not strictly ascending at {i}: {prev_id} >= {tid}")
        prev_id = tid

    return {
        "bytes": len(raw),
        "vocabCount": vocab_count,
        "hiddenSize": hidden_size,
        "blockSize": block_size,
        "unkRowIdx": unk_row_idx,
        "rowBytes": row_bytes,
    }


class Emb4Reader:
    """Pure-Python / optional-numpy EMB4 v1 reader matching Kotlin Emb4EmbeddingTable."""

    def __init__(self, source: Path | bytes) -> None:
        raw = source.read_bytes() if isinstance(source, Path) else source
        verify_emb4_bytes(raw)
        self.raw = raw
        _, _, vocab_count, hidden_size, block_size, unk_row_idx, token_ids_off, data_off = struct.unpack_from(
            EMB4_HEADER_FMT, raw, 0
        )
        self.vocab_count = vocab_count
        self.hidden_size = hidden_size
        self.block_size = block_size
        self.unk_row_idx = unk_row_idx
        self.token_ids_off = token_ids_off
        self.data_off = data_off
        self.blocks_per_row = hidden_size // block_size
        self.block_bytes = 2 + block_size // 2
        self.row_bytes = self.blocks_per_row * self.block_bytes
        self.token_ids = list(struct.unpack_from(f"<{vocab_count}I", raw, token_ids_off))

    def row_for_token_or_none(self, token_id: int) -> int | None:
        if token_id < 0:
            return None
        idx = bisect.bisect_left(self.token_ids, token_id)
        if idx < self.vocab_count and self.token_ids[idx] == token_id:
            return idx
        return None

    def row_for_token(self, token_id: int) -> int:
        hit = self.row_for_token_or_none(token_id)
        return self.unk_row_idx if hit is None else hit

    def dequantize_token_with_fallback_list(self, token_id: int, fallback: "Emb4Reader") -> list[float]:
        hit = self.row_for_token_or_none(token_id)
        if hit is not None:
            return self.dequantize_row_list(hit)
        return fallback.dequantize_token_list(token_id)

    def embed_sequence_with_fallback_np(self, input_ids: list[int], fallback: "Emb4Reader"):
        import numpy as np

        out = np.empty((1, len(input_ids), self.hidden_size), dtype=np.float32)
        for pos, tid in enumerate(input_ids):
            out[0, pos] = np.asarray(self.dequantize_token_with_fallback_list(int(tid), fallback), dtype=np.float32)
        return out

    def dequantize_row_list(self, row_idx: int) -> list[float]:
        out = [0.0] * self.hidden_size
        base = self.data_off + row_idx * self.row_bytes
        half = self.block_size // 2
        for b in range(self.blocks_per_row):
            boff = base + b * self.block_bytes
            scale = struct.unpack_from("<e", self.raw, boff)[0]
            dst = b * self.block_size
            for k in range(half):
                byte = self.raw[boff + 2 + k]
                q0 = (byte & 0x0F) - 8
                q1 = ((byte >> 4) & 0x0F) - 8
                out[dst + 2 * k] = q0 * scale
                out[dst + 2 * k + 1] = q1 * scale
        return out

    def dequantize_token_list(self, token_id: int) -> list[float]:
        return self.dequantize_row_list(self.row_for_token(token_id))

    def embed_sequence_np(self, input_ids: list[int]):
        import numpy as np

        out = np.empty((1, len(input_ids), self.hidden_size), dtype=np.float32)
        for pos, tid in enumerate(input_ids):
            out[0, pos] = np.asarray(self.dequantize_token_list(int(tid)), dtype=np.float32)
        return out
