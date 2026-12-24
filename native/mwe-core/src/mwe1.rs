use std::collections::HashMap;
use std::path::Path;

use crate::backing::BackingBytes;

pub const MWE1_MAGIC: &[u8; 4] = b"MWE1";
pub const MWE1_VERSION: u32 = 1;
pub const FILE_HEADER_SIZE: usize = 32;
pub const DIR_ENTRY_SIZE: usize = 16;
pub const SLICE_HEADER_SIZE: usize = 96;

pub const TRIE_NODE_SIZE: usize = 12;
pub const TRIE_EDGE_SIZE: usize = 8;
pub const CONTIG_ENTRY_SIZE: usize = 8;
pub const SEP_ENTRY_SIZE: usize = 16;
pub const SLOT_ENTRY_SIZE: usize = 16;
pub const REFL_ENTRY_SIZE: usize = 12;
pub const FLEX_ENTRY_SIZE: usize = 24;

pub const SLOT_GAP: u32 = 0xFFFF_FFFF;
pub const SLOT_POSS: u32 = 0xFFFF_FFFE;
pub const SLOT_REFL: u32 = 0xFFFF_FFFD;
pub const NO_ENTRY: i32 = -1;
pub const NO_TOKEN: u32 = 0xFFFF_FFFF;

pub const FLAG_BASIC_MOTION: u8 = 1 << 4;
pub const FLAG_REFL_SEP: u8 = 1 << 5;
pub const FLAG_FAST_PATH: u8 = 1 << 6;
pub const FLAG_BLOCKED: u8 = 1 << 7;

pub const TIERS: [&str; 8] = [
    "idiomatic",
    "functional",
    "phrasal_verb",
    "separable_verb",
    "reflexive_verb",
    "other_phrase",
    "llm_core",
    "corpus_lemmatized",
];

pub const TIER_PRIORITY_BY_CODE: [u8; 8] = [6, 5, 4, 4, 4, 1, 3, 2];

#[inline]
pub fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

#[inline]
pub fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
pub fn read_i32_le(buf: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
pub fn unpack_ratio(raw: u16) -> f64 {
    (raw as f64) / 65535.0
}

pub struct Mwe1Slice {
    backing: BackingBytes,
    base_off: usize,
    len: usize,
    pub str_pool_off: usize,
    pub str_pool_len: usize,
    pub str_offsets_off: usize,
    pub str_count: usize,
    pub lemma_keys_off: usize,
    pub lemma_count: usize,
    pub lemma_ranges_off: usize,
    pub lemma_vals_off: usize,
    pub trie_nodes_off: usize,
    pub trie_node_count: usize,
    pub trie_edges_off: usize,
    pub trie_edge_count: usize,
    pub entries_off: usize,
    pub entry_count: usize,
    pub sep_off: usize,
    pub sep_count: usize,
    pub slot_off: usize,
    pub slot_count: usize,
    pub slot_toks_off: usize,
    pub slot_toks_count: usize,
    pub refl_off: usize,
    pub refl_count: usize,
    pub flex_off: usize,
    pub flex_count: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct SepRow {
    pub verb_id: u32,
    pub part_id: u32,
    pub canon_id: u32,
    pub max_gap: u8,
    pub flags: u8,
    pub ratio_u16: u16,
}

#[derive(Debug, Clone, Copy)]
pub struct SlotRow {
    pub canon_id: u32,
    pub tok_start: u32,
    pub tok_len: u8,
    pub flags: u8,
    pub ratio_u16: u16,
}

#[derive(Debug, Clone, Copy)]
pub struct ReflRow {
    pub canon_id: u32,
    pub flags: u8,
    pub ratio_u16: u16,
}

#[derive(Debug, Clone, Copy)]
pub struct FlexRow {
    pub tok1: u32,
    pub tok2: u32,
    pub canon_id: u32,
    pub max_gap: u8,
    pub flags: u8,
    pub ratio_u16: u16,
}

impl Mwe1Slice {
    pub fn open_lang(raw: &[u8], lang: &str) -> Result<Self, String> {
        let index = parse_directory(raw)?;
        let (off, sz) = index
            .get(lang)
            .copied()
            .ok_or_else(|| format!("MWE1 missing slice for lang '{lang}'"))?;
        Self::from_backing(BackingBytes::Owned(raw[off..off + sz].to_vec()), 0, sz, lang)
    }

    pub fn open_lang_backing(backing: BackingBytes, lang: &str) -> Result<Self, String> {
        let (off, sz) = {
            let index = parse_directory(&backing)?;
            index
                .get(lang)
                .copied()
                .ok_or_else(|| format!("MWE1 missing slice for lang '{lang}'"))?
        };
        Self::from_backing(backing, off, sz, lang)
    }

    pub fn open_lang_file(path: &Path, lang: &str) -> Result<Self, String> {
        let backing = BackingBytes::from_file(path)?;
        Self::open_lang_backing(backing, lang)
    }

    fn from_backing(
        backing: BackingBytes,
        base_off: usize,
        blob_size: usize,
        code: &str,
    ) -> Result<Self, String> {
        if blob_size < SLICE_HEADER_SIZE
            || base_off
                .checked_add(blob_size)
                .map_or(true, |end| end > backing.len())
        {
            return Err(format!("[{code}] slice too small or out of bounds: {blob_size}"));
        }
        let data = &backing[base_off..base_off + blob_size];
        let f = |idx: usize| read_u32_le(data, idx * 4) as usize;
        let sl = Self {
            str_pool_off: f(0),
            str_pool_len: f(1),
            str_offsets_off: f(2),
            str_count: f(3),
            lemma_keys_off: f(4),
            lemma_count: f(5),
            lemma_ranges_off: f(6),
            lemma_vals_off: f(7),
            trie_nodes_off: f(8),
            trie_node_count: f(9),
            trie_edges_off: f(10),
            trie_edge_count: f(11),
            entries_off: f(12),
            entry_count: f(13),
            sep_off: f(14),
            sep_count: f(15),
            slot_off: f(16),
            slot_count: f(17),
            slot_toks_off: f(18),
            slot_toks_count: f(19),
            refl_off: f(20),
            refl_count: f(21),
            flex_off: f(22),
            flex_count: f(23),
            backing,
            base_off,
            len: blob_size,
        };
        let check = |off: usize, len: usize, label: &str| -> Result<(), String> {
            if off < SLICE_HEADER_SIZE
                || len > blob_size
                || off.checked_add(len).map_or(true, |end| end > blob_size)
            {
                return Err(format!(
                    "[{code}] {label} out of bounds: {off}+{len} > {blob_size}"
                ));
            }
            Ok(())
        };
        check(sl.str_pool_off, sl.str_pool_len, "str_pool")?;
        check(sl.str_offsets_off, (sl.str_count + 1) * 4, "str_offsets")?;
        check(sl.lemma_keys_off, sl.lemma_count * 4, "lemma_keys")?;
        check(sl.lemma_ranges_off, (sl.lemma_count + 1) * 4, "lemma_ranges")?;
        check(sl.trie_nodes_off, sl.trie_node_count * TRIE_NODE_SIZE, "trie_nodes")?;
        check(sl.trie_edges_off, sl.trie_edge_count * TRIE_EDGE_SIZE, "trie_edges")?;
        check(sl.entries_off, sl.entry_count * CONTIG_ENTRY_SIZE, "entries")?;
        check(sl.sep_off, sl.sep_count * SEP_ENTRY_SIZE, "sep")?;
        check(sl.slot_off, sl.slot_count * SLOT_ENTRY_SIZE, "slot")?;
        check(sl.slot_toks_off, sl.slot_toks_count * 4, "slot_toks")?;
        check(sl.refl_off, sl.refl_count * REFL_ENTRY_SIZE, "refl")?;
        check(sl.flex_off, sl.flex_count * FLEX_ENTRY_SIZE, "flex")?;
        if sl.lemma_count > 0 {
            let last_val_end =
                read_u32_le(sl.buf(), sl.lemma_ranges_off + sl.lemma_count * 4) as usize;
            check(sl.lemma_vals_off, last_val_end * 4, "lemma_vals")?;
        }
        Ok(sl)
    }

    #[inline]
    fn buf(&self) -> &[u8] {
        &self.backing[self.base_off..self.base_off + self.len]
    }

    #[inline]
    pub fn get_string_bytes(&self, sid: u32) -> &[u8] {
        let s = sid as usize;
        let data = self.buf();
        let s0 = read_u32_le(data, self.str_offsets_off + s * 4) as usize;
        let s1 = read_u32_le(data, self.str_offsets_off + (s + 1) * 4) as usize;
        &data[self.str_pool_off + s0..self.str_pool_off + s1]
    }

    #[inline]
    pub fn get_string(&self, sid: u32) -> String {
        String::from_utf8_lossy(self.get_string_bytes(sid)).into_owned()
    }

    pub fn find_string_id(&self, text: &str) -> i32 {
        let target = text.as_bytes();
        if self.str_count == 0 {
            return -1;
        }
        let mut lo: usize = 0;
        let mut hi: usize = self.str_count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let cur = self.get_string_bytes(mid as u32);
            match cur.cmp(target) {
                std::cmp::Ordering::Equal => return mid as i32,
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
            }
        }
        -1
    }

    pub fn get_lemmas(&self, word_id: u32) -> Vec<u32> {
        if self.lemma_count == 0 {
            return Vec::new();
        }
        let mut lo: usize = 0;
        let mut hi: usize = self.lemma_count;
        let mut found: Option<usize> = None;
        let data = self.buf();
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let k = read_u32_le(data, self.lemma_keys_off + mid * 4);
            match k.cmp(&word_id) {
                std::cmp::Ordering::Equal => {
                    found = Some(mid);
                    break;
                }
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
            }
        }
        let Some(idx) = found else {
            return Vec::new();
        };
        let r0 = read_u32_le(data, self.lemma_ranges_off + idx * 4) as usize;
        let r1 = read_u32_le(data, self.lemma_ranges_off + (idx + 1) * 4) as usize;
        let mut out = Vec::with_capacity(r1 - r0);
        for i in r0..r1 {
            out.push(read_u32_le(data, self.lemma_vals_off + i * 4));
        }
        out
    }

    #[inline]
    pub fn trie_node(&self, node_idx: usize) -> (u32, u32, i32) {
        let off = self.trie_nodes_off + node_idx * TRIE_NODE_SIZE;
        let data = self.buf();
        (
            read_u32_le(data, off),
            read_u32_le(data, off + 4),
            read_i32_le(data, off + 8),
        )
    }

    pub fn trie_step(&self, node_idx: usize, word_id: u32) -> i32 {
        let (edge_start, edge_count, _) = self.trie_node(node_idx);
        let data = self.buf();
        let mut lo: usize = 0;
        let mut hi: usize = edge_count as usize;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let off = self.trie_edges_off + (edge_start as usize + mid) * TRIE_EDGE_SIZE;
            let eid = read_u32_le(data, off);
            match eid.cmp(&word_id) {
                std::cmp::Ordering::Equal => return read_u32_le(data, off + 4) as i32,
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
            }
        }
        -1
    }

    #[inline]
    pub fn contig_entry(&self, entry_idx: usize) -> (u32, u16, u16) {
        let off = self.entries_off + entry_idx * CONTIG_ENTRY_SIZE;
        let data = self.buf();
        (
            read_u32_le(data, off),
            read_u16_le(data, off + 4),
            read_u16_le(data, off + 6),
        )
    }

    fn lower_bound_first_u32(&self, base_off: usize, count: usize, stride: usize, key: u32) -> usize {
        let data = self.buf();
        let mut lo = 0;
        let mut hi = count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let val = read_u32_le(data, base_off + mid * stride);
            if val < key {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    pub fn sep_for_verb(&self, verb_id: u32) -> Vec<SepRow> {
        let data = self.buf();
        let mut out = Vec::new();
        let mut i = self.lower_bound_first_u32(self.sep_off, self.sep_count, SEP_ENTRY_SIZE, verb_id);
        while i < self.sep_count {
            let off = self.sep_off + i * SEP_ENTRY_SIZE;
            let vid = read_u32_le(data, off);
            if vid != verb_id {
                break;
            }
            out.push(SepRow {
                verb_id: vid,
                part_id: read_u32_le(data, off + 4),
                canon_id: read_u32_le(data, off + 8),
                max_gap: data[off + 12],
                flags: data[off + 13],
                ratio_u16: read_u16_le(data, off + 14),
            });
            i += 1;
        }
        out
    }

    pub fn slots_for_head(&self, head_id: u32) -> Vec<SlotRow> {
        let data = self.buf();
        let mut out = Vec::new();
        let mut i = self.lower_bound_first_u32(self.slot_off, self.slot_count, SLOT_ENTRY_SIZE, head_id);
        while i < self.slot_count {
            let off = self.slot_off + i * SLOT_ENTRY_SIZE;
            if read_u32_le(data, off) != head_id {
                break;
            }
            out.push(SlotRow {
                canon_id: read_u32_le(data, off + 4),
                tok_start: read_u32_le(data, off + 8),
                tok_len: data[off + 12],
                flags: data[off + 13],
                ratio_u16: read_u16_le(data, off + 14),
            });
            i += 1;
        }
        out
    }

    pub fn slot_pattern(&self, tok_start: u32, tok_len: u8) -> Vec<u32> {
        let data = self.buf();
        let start = tok_start as usize;
        let len = tok_len as usize;
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            out.push(read_u32_le(data, self.slot_toks_off + (start + i) * 4));
        }
        out
    }

    pub fn refl_for_verb(&self, verb_id: u32) -> Option<ReflRow> {
        let data = self.buf();
        let i = self.lower_bound_first_u32(self.refl_off, self.refl_count, REFL_ENTRY_SIZE, verb_id);
        if i < self.refl_count {
            let off = self.refl_off + i * REFL_ENTRY_SIZE;
            if read_u32_le(data, off) == verb_id {
                return Some(ReflRow {
                    canon_id: read_u32_le(data, off + 4),
                    flags: read_u16_le(data, off + 8) as u8,
                    ratio_u16: read_u16_le(data, off + 10),
                });
            }
        }
        None
    }

    pub fn flex_for_head(&self, head_id: u32) -> Vec<FlexRow> {
        let data = self.buf();
        let mut out = Vec::new();
        let mut i = self.lower_bound_first_u32(self.flex_off, self.flex_count, FLEX_ENTRY_SIZE, head_id);
        while i < self.flex_count {
            let off = self.flex_off + i * FLEX_ENTRY_SIZE;
            if read_u32_le(data, off) != head_id {
                break;
            }
            out.push(FlexRow {
                tok1: read_u32_le(data, off + 4),
                tok2: read_u32_le(data, off + 8),
                canon_id: read_u32_le(data, off + 12),
                max_gap: data[off + 16],
                flags: data[off + 17],
                ratio_u16: read_u16_le(data, off + 18),
            });
            i += 1;
        }
        out
    }
}

fn parse_directory(raw: &[u8]) -> Result<HashMap<String, (usize, usize)>, String> {
    if raw.len() < FILE_HEADER_SIZE {
        return Err(format!("Truncated MWE1 header: {} bytes", raw.len()));
    }
    if &raw[0..4] != MWE1_MAGIC {
        return Err(format!("Invalid MWE1 magic: {:?}", &raw[0..4]));
    }
    let version = read_u32_le(raw, 4);
    if version != MWE1_VERSION {
        return Err(format!("Unsupported MWE1 version: {version}"));
    }
    let lang_count = read_u32_le(raw, 8) as usize;
    let dir_offset = read_u32_le(raw, 16) as usize;
    if lang_count == 0 {
        return Err("Invalid MWE1 lang_count: 0".to_string());
    }
    let dir_end = dir_offset
        .checked_add(lang_count * DIR_ENTRY_SIZE)
        .ok_or_else(|| "MWE1 dir overflow".to_string())?;
    if dir_end > raw.len() {
        return Err("Truncated MWE1 language directory".to_string());
    }
    let mut index = HashMap::with_capacity(lang_count);
    for i in 0..lang_count {
        let off = dir_offset + i * DIR_ENTRY_SIZE;
        let code_raw = &raw[off..off + 4];
        let trimmed_len = code_raw.iter().position(|&b| b == 0).unwrap_or(4);
        let code = std::str::from_utf8(&code_raw[..trimmed_len])
            .map_err(|_| "Invalid ASCII lang code in MWE1 directory".to_string())?
            .to_string();
        let blob_off = read_u32_le(raw, off + 4) as usize;
        let blob_size = read_u32_le(raw, off + 8) as usize;
        if blob_size < SLICE_HEADER_SIZE
            || blob_off
                .checked_add(blob_size)
                .map_or(true, |end| end > raw.len())
        {
            return Err(format!("Invalid slice bounds for {code}: off={blob_off} size={blob_size}"));
        }
        index.insert(code, (blob_off, blob_size));
    }
    Ok(index)
}
