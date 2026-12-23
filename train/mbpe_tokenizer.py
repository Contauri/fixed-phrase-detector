#!/usr/bin/env python3
"""Pure Python MBPE v1 / v2 / v3 tokenizer loaded directly from mwe_bpe.bin."""

from __future__ import annotations

import re
import struct
import unicodedata
from pathlib import Path

SEQ_LEN = 64
MAX_WORDS = 48
BOS_ID = 2
EOS_ID = 1
PAD_ID = 0
UNK_ID = 3
_ID_BITS = 18
_ID_MASK = (1 << _ID_BITS) - 1


def _align4(offset: int) -> int:
    return (offset + 3) & ~3


class StandaloneMbpeTokenizer:
    """Pure Python MBPE v1, v2, or v3 tokenizer loaded directly from mwe_bpe.bin."""

    def __init__(self, path: Path) -> None:
        raw = path.read_bytes()
        magic = raw[:4]
        version = struct.unpack_from("<I", raw, 4)[0]
        assert magic == b"MBPE" and version in (1, 2, 3), f"Unsupported MBPE magic={magic!r} version={version}"
        self.version = version
        self.raw = raw
        self.merges: dict[tuple[int, int], tuple[int, int]] = {}
        self.vocab: dict[str, int] = {}

        if version == 1:
            _, _, vocab_count, merge_count, pool_bytes = struct.unpack_from("<4sIIII", raw, 0)
            pool_start = 20
            offsets_start = pool_start + pool_bytes
            merges_start = offsets_start + (vocab_count + 1) * 4
            for rank in range(merge_count):
                l_id, r_id, m_id = struct.unpack_from("<III", raw, merges_start + rank * 12)
                self.merges[(l_id, r_id)] = (rank, m_id)
            self._load_dense_vocab(raw, pool_start, offsets_start, vocab_count)
        elif version == 2:
            _, _, vocab_count, merge_count, pool_bytes, merges_off = struct.unpack_from("<4sIIIII", raw, 0)
            pool_start = 24
            offsets_start = pool_start + pool_bytes
            for i in range(merge_count):
                l_id, r_id, rank, m_id = struct.unpack_from("<IIII", raw, merges_off + i * 16)
                self.merges[(l_id, r_id)] = (rank, m_id)
            self._load_dense_vocab(raw, pool_start, offsets_start, vocab_count)
        else:
            _, _, _vocab_count, entry_count, merge_count, pool_bytes, merges_off = struct.unpack_from(
                "<4sIIIIII", raw, 0
            )
            pool_start = 28
            entries_off = _align4(pool_start + pool_bytes)
            offsets_off = entries_off + entry_count * 4
            prev = struct.unpack_from("<I", raw, offsets_off)[0]
            for i in range(entry_count):
                tid = struct.unpack_from("<I", raw, entries_off + i * 4)[0]
                nxt = struct.unpack_from("<I", raw, offsets_off + (i + 1) * 4)[0]
                s = raw[pool_start + prev : pool_start + nxt].decode("utf-8", errors="ignore")
                self.vocab[s] = tid
                prev = nxt
            vals_off = merges_off + merge_count * 5
            for i in range(merge_count):
                k_off = merges_off + i * 5
                v_off = vals_off + i * 5
                key = int.from_bytes(raw[k_off : k_off + 5], "little")
                val = int.from_bytes(raw[v_off : v_off + 5], "little")
                self.merges[(key >> _ID_BITS, key & _ID_MASK)] = (val >> _ID_BITS, val & _ID_MASK)

        self.byte_ids = [self.vocab.get(f"<0x{b:02X}>", UNK_ID) for b in range(256)]
        if self.byte_ids[0x09] == UNK_ID and "\t" in self.vocab:
            self.byte_ids[0x09] = self.vocab["\t"]
        self.cache: dict[str, list[int]] = {}

    def _load_dense_vocab(self, raw: bytes, pool_start: int, offsets_start: int, vocab_count: int) -> None:
        prev = struct.unpack_from("<I", raw, offsets_start)[0]
        for tid in range(vocab_count):
            nxt = struct.unpack_from("<I", raw, offsets_start + (tid + 1) * 4)[0]
            if nxt - prev <= 4 or (nxt - prev == 6 and raw[pool_start + prev : pool_start + prev + 3] == b"<0x"):
                s = raw[pool_start + prev : pool_start + nxt].decode("utf-8", errors="ignore")
                self.vocab[s] = tid
            prev = nxt

    def _lookup_merge(self, left_id: int, right_id: int) -> tuple[int, int] | None:
        return self.merges.get((left_id, right_id))

    def _encode_piece(self, piece: str) -> list[int]:
        cached = self.cache.get(piece)
        if cached is not None:
            return cached
        ids: list[int] = []
        for ch in piece:
            direct = self.vocab.get(ch)
            if direct is not None:
                ids.append(direct)
            else:
                for b in ch.encode("utf-8"):
                    ids.append(self.byte_ids[b])
        while len(ids) >= 2:
            best_rank = None
            best_pair = None
            best_merged = 0
            for i in range(len(ids) - 1):
                hit = self._lookup_merge(ids[i], ids[i + 1])
                if hit is not None and (best_rank is None or hit[0] < best_rank):
                    best_rank, best_merged = hit
                    best_pair = (ids[i], ids[i + 1])
            if best_pair is None:
                break
            out: list[int] = []
            i = 0
            while i < len(ids):
                if i + 1 < len(ids) and ids[i] == best_pair[0] and ids[i + 1] == best_pair[1]:
                    out.append(best_merged)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        self.cache[piece] = ids
        return ids

    def encode_words(self, words: list[str], token_ids: list[int]) -> tuple[list[int], list[int], list[list[int]], list[int]]:
        input_ids = [BOS_ID]
        spans: list[list[int]] = []
        kept: list[int] = []
        limit = SEQ_LEN - 1
        for word, tid in zip(words[:MAX_WORDS], token_ids[:MAX_WORDS]):
            if len(input_ids) >= limit:
                break
            norm = unicodedata.normalize("NFC", word).replace(" ", "▁")
            pref = norm if norm.startswith("▁") else ("▁" + norm)
            sub_ids: list[int] = []
            for p in re.findall(r"▁[^▁]*|[^▁]+", pref):
                sub_ids.extend(self._encode_piece(p))
            if not sub_ids:
                continue
            start = len(input_ids)
            for sid in sub_ids:
                if len(input_ids) >= limit:
                    break
                input_ids.append(sid)
            end = len(input_ids)
            if end > start:
                spans.append([start, end])
                kept.append(tid)
        input_ids.append(EOS_ID)
        attn = [1] * len(input_ids) + [0] * (SEQ_LEN - len(input_ids))
        input_ids.extend([PAD_ID] * (SEQ_LEN - len(input_ids)))
        return input_ids, attn, spans, kept
