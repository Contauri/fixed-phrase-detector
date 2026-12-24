#!/usr/bin/env python3
"""MWE1 v1 flat little-endian binary format for memory-mapped Stage 1 lexicons.

Every language slice is self-contained with offsets relative to the slice start,
so mobile clients map only the active book's language slice with zero JSON parsing.
"""

from __future__ import annotations

import bisect
import struct
import unicodedata
from pathlib import Path


def _strip_all_acute(text: str) -> str:
    d = unicodedata.normalize("NFD", text)
    return unicodedata.normalize("NFC", "".join(ch for ch in d if ch != "\u0301"))

MWE1_MAGIC = b"MWE1"
MWE1_VERSION = 1
FILE_HEADER_FMT = "<4sIIII12s"
FILE_HEADER_SIZE = struct.calcsize(FILE_HEADER_FMT)  # 32
DIR_ENTRY_FMT = "<4sIII"
DIR_ENTRY_SIZE = struct.calcsize(DIR_ENTRY_FMT)  # 16
SLICE_HEADER_FMT = "<24I"
SLICE_HEADER_SIZE = struct.calcsize(SLICE_HEADER_FMT)  # 96

TRIE_NODE_FMT = "<IIi"
TRIE_NODE_SIZE = struct.calcsize(TRIE_NODE_FMT)  # 12
TRIE_EDGE_FMT = "<II"
TRIE_EDGE_SIZE = struct.calcsize(TRIE_EDGE_FMT)  # 8
CONTIG_ENTRY_FMT = "<IHH"
CONTIG_ENTRY_SIZE = struct.calcsize(CONTIG_ENTRY_FMT)  # 8
SEP_ENTRY_FMT = "<IIIBBH"
SEP_ENTRY_SIZE = struct.calcsize(SEP_ENTRY_FMT)  # 16
SLOT_ENTRY_FMT = "<IIIBBH"
SLOT_ENTRY_SIZE = struct.calcsize(SLOT_ENTRY_FMT)  # 16
REFL_ENTRY_FMT = "<IIHH"
REFL_ENTRY_SIZE = struct.calcsize(REFL_ENTRY_FMT)  # 12
FLEX_ENTRY_FMT = "<IIIIBBHI"
FLEX_ENTRY_SIZE = struct.calcsize(FLEX_ENTRY_FMT)  # 24

SLOT_GAP = 0xFFFFFFFF
SLOT_POSS = 0xFFFFFFFE
SLOT_REFL = 0xFFFFFFFD
NO_ENTRY = -1
NO_TOKEN = 0xFFFFFFFF

FLAG_BASIC_MOTION = 1 << 4
FLAG_SLOT_OR_REFL = 1 << 5
FLAG_REFL_SEP = 1 << 5
FLAG_FLEX_REVERSED = 1 << 4
FLAG_FAST_PATH = 1 << 6
FLAG_BLOCKED = 1 << 7

TIERS = (
    "idiomatic",          # 0
    "functional",         # 1
    "phrasal_verb",       # 2
    "separable_verb",     # 3
    "reflexive_verb",     # 4
    "other_phrase",       # 5
    "llm_core",           # 6
    "corpus_lemmatized",  # 7
)
TIER_TO_CODE = {name: idx for idx, name in enumerate(TIERS)}
TIER_PRIORITY_BY_CODE = (6, 5, 4, 4, 4, 1, 3, 2)
TIER_ONEHOT_BY_CODE = (0, 1, 2, 3, 4, 5, 6, 6)


def pack_ratio(ratio: float) -> int:
    clamped = max(0.0, min(1.0, float(ratio)))
    return int(round(clamped * 65535.0))


def unpack_ratio(raw: int) -> float:
    return raw / 65535.0


def verify_mwe1_bytes(raw: bytes) -> dict[str, object]:
    """Validate MWE1 v1 header, directory, and every language slice bounds."""
    if len(raw) < FILE_HEADER_SIZE:
        raise ValueError(f"Truncated MWE1 header: {len(raw)} bytes")
    magic, version, lang_count, _flags, dir_offset, _reserved = struct.unpack_from(FILE_HEADER_FMT, raw, 0)
    if magic != MWE1_MAGIC:
        raise ValueError(f"Invalid MWE1 magic: {magic!r}")
    if version != MWE1_VERSION:
        raise ValueError(f"Unsupported MWE1 version: {version}")
    if lang_count <= 0:
        raise ValueError(f"Invalid MWE1 lang_count: {lang_count}")
    if dir_offset + lang_count * DIR_ENTRY_SIZE > len(raw):
        raise ValueError("Truncated MWE1 language directory")

    langs: dict[str, dict[str, int]] = {}
    for i in range(lang_count):
        code_raw, blob_off, blob_size, _res = struct.unpack_from(DIR_ENTRY_FMT, raw, dir_offset + i * DIR_ENTRY_SIZE)
        code = code_raw.rstrip(b"\x00").decode("ascii")
        if blob_size < SLICE_HEADER_SIZE or blob_off + blob_size > len(raw):
            raise ValueError(f"Invalid slice bounds for {code}: off={blob_off} size={blob_size}")
        hdr = struct.unpack_from(SLICE_HEADER_FMT, raw, blob_off)
        (
            str_pool_off, str_pool_len, str_offsets_off, str_count,
            lemma_keys_off, lemma_count, lemma_ranges_off, lemma_vals_off,
            trie_nodes_off, trie_node_count, trie_edges_off, trie_edge_count,
            entries_off, entry_count,
            sep_off, sep_count,
            slot_off, slot_count, slot_toks_off, slot_toks_count,
            refl_off, refl_count,
            flex_off, flex_count,
        ) = hdr

        def check_range(off: int, length: int, label: str) -> None:
            if off < SLICE_HEADER_SIZE or off + length > blob_size:
                raise ValueError(f"[{code}] {label} out of bounds: {off}+{length} > {blob_size}")

        check_range(str_pool_off, str_pool_len, "str_pool")
        check_range(str_offsets_off, (str_count + 1) * 4, "str_offsets")
        check_range(lemma_keys_off, lemma_count * 4, "lemma_keys")
        check_range(lemma_ranges_off, (lemma_count + 1) * 4, "lemma_ranges")
        check_range(trie_nodes_off, trie_node_count * TRIE_NODE_SIZE, "trie_nodes")
        check_range(trie_edges_off, trie_edge_count * TRIE_EDGE_SIZE, "trie_edges")
        check_range(entries_off, entry_count * CONTIG_ENTRY_SIZE, "entries")
        check_range(sep_off, sep_count * SEP_ENTRY_SIZE, "sep")
        check_range(slot_off, slot_count * SLOT_ENTRY_SIZE, "slot")
        check_range(slot_toks_off, slot_toks_count * 4, "slot_toks")
        check_range(refl_off, refl_count * REFL_ENTRY_SIZE, "refl")
        check_range(flex_off, flex_count * FLEX_ENTRY_SIZE, "flex")
        if lemma_count > 0:
            last_val_end = struct.unpack_from("<I", raw, blob_off + lemma_ranges_off + lemma_count * 4)[0]
            check_range(lemma_vals_off, last_val_end * 4, "lemma_vals")

        langs[code] = {
            "bytes": blob_size,
            "strings": str_count,
            "lemmas": lemma_count,
            "trieNodes": trie_node_count,
            "entries": entry_count,
            "sep": sep_count,
            "slots": slot_count,
            "refl": refl_count,
            "flex": flex_count,
        }
    return {"bytes": len(raw), "version": version, "langCount": lang_count, "langs": langs}


class Mwe1LanguageSlice:
    """Zero-copy read-only view over one language slice inside an MWE1 v1 file."""

    def __init__(self, buf: bytes | memoryview, blob_off: int, blob_size: int) -> None:
        self.buf = memoryview(buf)[blob_off : blob_off + blob_size]
        hdr = struct.unpack_from(SLICE_HEADER_FMT, self.buf, 0)
        (
            self.str_pool_off, self.str_pool_len, self.str_offsets_off, self.str_count,
            self.lemma_keys_off, self.lemma_count, self.lemma_ranges_off, self.lemma_vals_off,
            self.trie_nodes_off, self.trie_node_count, self.trie_edges_off, self.trie_edge_count,
            self.entries_off, self.entry_count,
            self.sep_off, self.sep_count,
            self.slot_off, self.slot_count, self.slot_toks_off, self.slot_toks_count,
            self.refl_off, self.refl_count,
            self.flex_off, self.flex_count,
        ) = hdr
        self._str_pool = self.buf[self.str_pool_off : self.str_pool_off + self.str_pool_len]

    def get_string_bytes(self, sid: int) -> bytes:
        s0 = struct.unpack_from("<I", self.buf, self.str_offsets_off + sid * 4)[0]
        s1 = struct.unpack_from("<I", self.buf, self.str_offsets_off + (sid + 1) * 4)[0]
        return bytes(self._str_pool[s0:s1])

    def get_string(self, sid: int) -> str:
        return self.get_string_bytes(sid).decode("utf-8")

    def find_string_id(self, text: str) -> int:
        target = text.encode("utf-8")
        lo, hi = 0, self.str_count - 1
        while lo <= hi:
            mid = (lo + hi) >> 1
            cur = self.get_string_bytes(mid)
            if cur == target:
                return mid
            if cur < target:
                lo = mid + 1
            else:
                hi = mid - 1
        return -1

    def get_lemmas(self, word_id: int) -> list[int]:
        if self.lemma_count == 0:
            return []
        lo, hi = 0, self.lemma_count - 1
        idx = -1
        while lo <= hi:
            mid = (lo + hi) >> 1
            k = struct.unpack_from("<I", self.buf, self.lemma_keys_off + mid * 4)[0]
            if k == word_id:
                idx = mid
                break
            if k < word_id:
                lo = mid + 1
            else:
                hi = mid - 1
        if idx < 0:
            return []
        r0 = struct.unpack_from("<I", self.buf, self.lemma_ranges_off + idx * 4)[0]
        r1 = struct.unpack_from("<I", self.buf, self.lemma_ranges_off + (idx + 1) * 4)[0]
        return list(struct.unpack_from(f"<{r1 - r0}I", self.buf, self.lemma_vals_off + r0 * 4))

    def trie_node(self, node_idx: int) -> tuple[int, int, int]:
        return struct.unpack_from(TRIE_NODE_FMT, self.buf, self.trie_nodes_off + node_idx * TRIE_NODE_SIZE)

    def trie_step(self, node_idx: int, word_id: int) -> int:
        edge_start, edge_count, _entry_idx = self.trie_node(node_idx)
        lo, hi = 0, edge_count - 1
        while lo <= hi:
            mid = (lo + hi) >> 1
            eid, child = struct.unpack_from(
                TRIE_EDGE_FMT, self.buf, self.trie_edges_off + (edge_start + mid) * TRIE_EDGE_SIZE
            )
            if eid == word_id:
                return child
            if eid < word_id:
                lo = mid + 1
            else:
                hi = mid - 1
        return -1

    def contig_entry(self, entry_idx: int) -> tuple[int, int, int]:
        return struct.unpack_from(CONTIG_ENTRY_FMT, self.buf, self.entries_off + entry_idx * CONTIG_ENTRY_SIZE)

    def _lower_bound_first_u32(self, base_off: int, count: int, stride: int, key: int) -> int:
        lo, hi = 0, count
        while lo < hi:
            mid = (lo + hi) >> 1
            val = struct.unpack_from("<I", self.buf, base_off + mid * stride)[0]
            if val < key:
                lo = mid + 1
            else:
                hi = mid
        return lo

    def sep_for_verb(self, verb_id: int) -> list[tuple[int, int, int, int, int, int]]:
        out = []
        i = self._lower_bound_first_u32(self.sep_off, self.sep_count, SEP_ENTRY_SIZE, verb_id)
        while i < self.sep_count:
            row = struct.unpack_from(SEP_ENTRY_FMT, self.buf, self.sep_off + i * SEP_ENTRY_SIZE)
            if row[0] != verb_id:
                break
            out.append(row)
            i += 1
        return out

    def slots_for_head(self, head_id: int) -> list[tuple[int, int, int, int, int, int]]:
        out = []
        i = self._lower_bound_first_u32(self.slot_off, self.slot_count, SLOT_ENTRY_SIZE, head_id)
        while i < self.slot_count:
            row = struct.unpack_from(SLOT_ENTRY_FMT, self.buf, self.slot_off + i * SLOT_ENTRY_SIZE)
            if row[0] != head_id:
                break
            out.append(row)
            i += 1
        return out

    def slot_pattern(self, tok_start: int, tok_len: int) -> list[int]:
        return list(struct.unpack_from(f"<{tok_len}I", self.buf, self.slot_toks_off + tok_start * 4))

    def refl_for_verb(self, verb_id: int) -> tuple[int, int, int, int] | None:
        i = self._lower_bound_first_u32(self.refl_off, self.refl_count, REFL_ENTRY_SIZE, verb_id)
        if i < self.refl_count:
            row = struct.unpack_from(REFL_ENTRY_FMT, self.buf, self.refl_off + i * REFL_ENTRY_SIZE)
            if row[0] == verb_id:
                return row
        return None

    def flex_for_head(self, head_id: int) -> list[tuple[int, int, int, int, int, int, int, int]]:
        out = []
        i = self._lower_bound_first_u32(self.flex_off, self.flex_count, FLEX_ENTRY_SIZE, head_id)
        while i < self.flex_count:
            row = struct.unpack_from(FLEX_ENTRY_FMT, self.buf, self.flex_off + i * FLEX_ENTRY_SIZE)
            if row[0] != head_id:
                break
            out.append(row)
            i += 1
        return out


class Mwe1Reader:
    def __init__(self, path: Path) -> None:
        self.raw = path.read_bytes()
        verify_mwe1_bytes(self.raw)
        _, _, lang_count, _, dir_offset, _ = struct.unpack_from(FILE_HEADER_FMT, self.raw, 0)
        self.index: dict[str, tuple[int, int]] = {}
        for i in range(lang_count):
            code_raw, off, sz, _ = struct.unpack_from(DIR_ENTRY_FMT, self.raw, dir_offset + i * DIR_ENTRY_SIZE)
            self.index[code_raw.rstrip(b"\x00").decode("ascii")] = (off, sz)
        self._slices: dict[str, Mwe1LanguageSlice] = {}

    def slice_for(self, lang: str) -> Mwe1LanguageSlice:
        if lang not in self._slices:
            off, sz = self.index[lang]
            self._slices[lang] = Mwe1LanguageSlice(self.raw, off, sz)
        return self._slices[lang]


def _align4(buf: bytearray) -> None:
    rem = len(buf) & 3
    if rem:
        buf.extend(b"\x00" * (4 - rem))


def compile_language_slice(
    lang: str,
    lex: dict,
    lemmas: dict[str, list[str]],
    aa_b: set[str],
    bl_active: set[str],
    flex_reversible_langs: set[str],
) -> bytes:
    # Collect all strings needed for binary search & canonical phrase reporting.
    strings: set[str] = set()
    for form, lms in lemmas.items():
        strings.add(form)
        strings.update(lms)
    for e in lex.get("contiguous", []):
        strings.update(e["tokens"])
        strings.add(str(e.get("canonical", "")))
    for e in lex.get("separable_frames", []):
        strings.add(e["verb_lemma"])
        strings.add(e["particle"])
        strings.add(str(e.get("canonical", "")))
    for e in lex.get("slot_templates", []):
        strings.add(str(e.get("canonical", "")))
        for tok in e["pattern"]:
            if tok not in ("GAP", "POSS", "REFL"):
                strings.add(tok)
    for e in lex.get("reflexive_frames", []):
        strings.add(e["verb_lemma"])
        strings.add(str(e.get("canonical", "")))
    for e in lex.get("flex_frames", []):
        strings.update(e["tokens"])
        strings.add(str(e.get("canonical", "")))

    sorted_strs = sorted(strings, key=lambda s: s.encode("utf-8"))
    sid = {s: idx for idx, s in enumerate(sorted_strs)}

    str_pool = bytearray()
    str_offsets = [0]
    for s in sorted_strs:
        str_pool.extend(s.encode("utf-8"))
        str_offsets.append(len(str_pool))

    # Lemmas sorted by surface word_id.
    lemma_items = sorted(
        ((sid[form], [sid[l] for l in lms if l in sid]) for form, lms in lemmas.items() if form in sid),
        key=lambda x: x[0],
    )
    lemma_keys = [k for k, _ in lemma_items]
    lemma_ranges = [0]
    lemma_vals: list[int] = []
    for _, vs in lemma_items:
        lemma_vals.extend(vs)
        lemma_ranges.append(len(lemma_vals))

    # Contiguous trie & entries (identical duplicate-resolution priority to Stage1Matcher12).
    children_map: list[dict[int, int]] = [{}]
    node_entry: list[int] = [NO_ENTRY]
    entries: list[tuple[int, int, int]] = []

    for e in lex.get("contiguous", []):
        node = 0
        for tok in e["tokens"]:
            wid = sid[tok]
            nxt = children_map[node].get(wid)
            if nxt is None:
                nxt = len(children_map)
                children_map[node][wid] = nxt
                children_map.append({})
                node_entry.append(NO_ENTRY)
            node = nxt
        cn = str(e.get("canonical", ""))
        cn_low = cn.lower()
        cn_stripped = _strip_all_acute(cn_low)
        tcode = TIER_TO_CODE.get(str(e["tier"]), 5)
        flags = tcode
        if e.get("is_basic_motion"):
            flags |= FLAG_BASIC_MOTION
        if cn_low in aa_b or cn_stripped in aa_b:
            flags |= FLAG_FAST_PATH
        if cn_low in bl_active or cn_stripped in bl_active:
            flags |= FLAG_BLOCKED
        ratio_u16 = pack_ratio(e.get("idiom_ratio", 0.0))
        prev_idx = node_entry[node]
        if prev_idx == NO_ENTRY:
            node_entry[node] = len(entries)
            entries.append((sid[cn], flags, ratio_u16))
        else:
            prev_flags = entries[prev_idx][1]
            if TIER_PRIORITY_BY_CODE[tcode] > TIER_PRIORITY_BY_CODE[prev_flags & 0x0F]:
                entries[prev_idx] = (sid[cn], flags, ratio_u16)

    trie_nodes: list[tuple[int, int, int]] = []
    trie_edges: list[tuple[int, int]] = []
    for ni in range(len(children_map)):
        ch = children_map[ni]
        start = len(trie_edges)
        for wid in sorted(ch.keys()):
            trie_edges.append((wid, ch[wid]))
        trie_nodes.append((start, len(ch), node_entry[ni]))

    # Separable frames.
    sep_rows: list[tuple[int, int, int, int, int, int]] = []
    for e in lex.get("separable_frames", []):
        cn = str(e.get("canonical", ""))
        tcode = TIER_TO_CODE.get(str(e["tier"]), 3)
        flags = tcode
        if e.get("is_basic_motion"):
            flags |= FLAG_BASIC_MOTION
        if e.get("is_refl_sep"):
            flags |= FLAG_REFL_SEP
        if cn.lower() in bl_active:
            flags |= FLAG_BLOCKED
        sep_rows.append((sid[e["verb_lemma"]], sid[e["particle"]], sid[cn], int(e["max_gap"]), flags, pack_ratio(e.get("idiom_ratio", 0.0))))
    sep_rows.sort(key=lambda r: (r[0], r[1]))

    # Slot templates (skip templates starting with a sentinel slot, which word-keyed lookup cannot index).
    slot_rows: list[tuple[int, int, int, int, int, int]] = []
    slot_toks: list[int] = []
    raw_slots = sorted(
        (e for e in lex.get("slot_templates", []) if e["pattern"] and e["pattern"][0] not in ("GAP", "POSS", "REFL")),
        key=lambda e: sid[e["pattern"][0]],
    )
    for e in raw_slots:
        pat = e["pattern"]
        t_start = len(slot_toks)
        for tok in pat:
            if tok == "GAP":
                slot_toks.append(SLOT_GAP)
            elif tok == "POSS":
                slot_toks.append(SLOT_POSS)
            elif tok == "REFL":
                slot_toks.append(SLOT_REFL)
            else:
                slot_toks.append(sid[tok])
        cn = str(e.get("canonical", ""))
        tcode = TIER_TO_CODE.get(str(e["tier"]), 5)
        flags = tcode | (FLAG_BLOCKED if cn.lower() in bl_active else 0)
        slot_rows.append((sid[pat[0]], sid[cn], t_start, len(pat), flags, pack_ratio(e.get("idiom_ratio", 0.0))))

    # Reflexive frames.
    refl_by_verb: dict[int, tuple[int, int, int, int]] = {}
    for e in lex.get("reflexive_frames", []):
        cn = str(e.get("canonical", ""))
        tcode = TIER_TO_CODE.get(str(e["tier"]), 4)
        flags = tcode | (FLAG_BLOCKED if cn.lower() in bl_active else 0)
        vid = sid[e["verb_lemma"]]
        refl_by_verb[vid] = (vid, sid[cn], flags, pack_ratio(e.get("idiom_ratio", 0.0)))
    refl_rows = [refl_by_verb[k] for k in sorted(refl_by_verb.keys())]

    # Flex frames (pre-expanding reversible 2-token frames).
    flex_rows: list[tuple[int, int, int, int, int, int, int, int]] = []
    for e in lex.get("flex_frames", []):
        toks = e["tokens"]
        cn = str(e.get("canonical", ""))
        tcode = TIER_TO_CODE.get(str(e["tier"]), 5)
        base_flags = tcode | (FLAG_BLOCKED if cn.lower() in bl_active else 0)
        mg = int(e.get("max_gap", 4))
        ratio_u16 = pack_ratio(e.get("idiom_ratio", 0.0))
        if len(toks) == 2:
            t0, t1 = sid[toks[0]], sid[toks[1]]
            flex_rows.append((t0, t1, NO_TOKEN, sid[cn], mg, base_flags, ratio_u16, 0))
            if t1 != t0 and lang in flex_reversible_langs:
                flex_rows.append((t1, t0, NO_TOKEN, sid[cn], mg, base_flags | FLAG_FLEX_REVERSED, ratio_u16, 0))
        elif len(toks) == 3:
            flex_rows.append((sid[toks[0]], sid[toks[1]], sid[toks[2]], sid[cn], mg, base_flags, ratio_u16, 0))
    flex_rows.sort(key=lambda r: (r[0], r[1], r[2]))

    # Serialize slice with 4-byte alignment for every table.
    out = bytearray(SLICE_HEADER_SIZE)

    def append_bytes(data: bytes) -> int:
        _align4(out)
        off = len(out)
        out.extend(data)
        return off

    str_pool_off = append_bytes(bytes(str_pool))
    str_offsets_off = append_bytes(struct.pack(f"<{len(str_offsets)}I", *str_offsets))
    lemma_keys_off = append_bytes(struct.pack(f"<{len(lemma_keys)}I", *lemma_keys) if lemma_keys else b"")
    lemma_ranges_off = append_bytes(struct.pack(f"<{len(lemma_ranges)}I", *lemma_ranges))
    lemma_vals_off = append_bytes(struct.pack(f"<{len(lemma_vals)}I", *lemma_vals) if lemma_vals else b"")

    tn_buf = bytearray()
    for row in trie_nodes:
        tn_buf.extend(struct.pack(TRIE_NODE_FMT, *row))
    trie_nodes_off = append_bytes(bytes(tn_buf))

    te_buf = bytearray()
    for row in trie_edges:
        te_buf.extend(struct.pack(TRIE_EDGE_FMT, *row))
    trie_edges_off = append_bytes(bytes(te_buf))

    en_buf = bytearray()
    for row in entries:
        en_buf.extend(struct.pack(CONTIG_ENTRY_FMT, *row))
    entries_off = append_bytes(bytes(en_buf))

    sp_buf = bytearray()
    for row in sep_rows:
        sp_buf.extend(struct.pack(SEP_ENTRY_FMT, *row))
    sep_off = append_bytes(bytes(sp_buf))

    sl_buf = bytearray()
    for row in slot_rows:
        sl_buf.extend(struct.pack(SLOT_ENTRY_FMT, *row))
    slot_off = append_bytes(bytes(sl_buf))

    slot_toks_off = append_bytes(struct.pack(f"<{len(slot_toks)}I", *slot_toks) if slot_toks else b"")

    rf_buf = bytearray()
    for row in refl_rows:
        rf_buf.extend(struct.pack(REFL_ENTRY_FMT, *row))
    refl_off = append_bytes(bytes(rf_buf))

    fl_buf = bytearray()
    for row in flex_rows:
        fl_buf.extend(struct.pack(FLEX_ENTRY_FMT, *row))
    flex_off = append_bytes(bytes(fl_buf))

    struct.pack_into(
        SLICE_HEADER_FMT, out, 0,
        str_pool_off, len(str_pool), str_offsets_off, len(sorted_strs),
        lemma_keys_off, len(lemma_keys), lemma_ranges_off, lemma_vals_off,
        trie_nodes_off, len(trie_nodes), trie_edges_off, len(trie_edges),
        entries_off, len(entries),
        sep_off, len(sep_rows),
        slot_off, len(slot_rows), slot_toks_off, len(slot_toks),
        refl_off, len(refl_rows),
        flex_off, len(flex_rows),
    )
    return bytes(out)


def write_mwe1_bundle(out_path: Path, slices_by_lang: dict[str, bytes]) -> dict[str, object]:
    codes = sorted(slices_by_lang.keys())
    buf = bytearray(FILE_HEADER_SIZE + len(codes) * DIR_ENTRY_SIZE)
    dir_entries = []
    for code in codes:
        _align4(buf)
        off = len(buf)
        data = slices_by_lang[code]
        buf.extend(data)
        dir_entries.append((code.encode("ascii").ljust(4, b"\x00"), off, len(data), 0))
    struct.pack_into(FILE_HEADER_FMT, buf, 0, MWE1_MAGIC, MWE1_VERSION, len(codes), 0, FILE_HEADER_SIZE, b"\x00" * 12)
    for idx, entry in enumerate(dir_entries):
        struct.pack_into(DIR_ENTRY_FMT, buf, FILE_HEADER_SIZE + idx * DIR_ENTRY_SIZE, *entry)
    out_path.write_bytes(bytes(buf))
    return verify_mwe1_bytes(bytes(buf))
