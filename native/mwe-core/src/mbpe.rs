use std::collections::HashMap;
use std::path::Path;

use serde::Serialize;
use unicode_normalization::UnicodeNormalization;

use crate::backing::BackingBytes;
use crate::mwe1::read_u32_le;

pub const SEQ_LEN: usize = 64;
pub const MAX_WORDS: usize = 48;
pub const BOS_ID: i32 = 2;
pub const EOS_ID: i32 = 1;
pub const PAD_ID: i32 = 0;
pub const UNK_ID: i32 = 3;

const MBPE_MAGIC: &[u8; 4] = b"MBPE";
const HEADER_BYTES: usize = 28;
const ID_BITS: u32 = 18;
const ID_MASK: u64 = (1u64 << ID_BITS) - 1;
const KEY_BYTES: usize = 5;
const VAL_BYTES: usize = 5;
const MAX_VOCAB_BOUND: u32 = 1 << 18;
const MAX_MERGE_COUNT: u32 = 1 << 22;

#[inline]
fn align4(off: usize) -> usize {
    (off + 3) & !3
}

#[inline]
fn read_u40_le(buf: &[u8], off: usize) -> u64 {
    (buf[off] as u64)
        | ((buf[off + 1] as u64) << 8)
        | ((buf[off + 2] as u64) << 16)
        | ((buf[off + 3] as u64) << 24)
        | ((buf[off + 4] as u64) << 32)
}

#[derive(Debug, Clone, Serialize)]
pub struct EncodedWords {
    pub input_ids: Vec<i32>,
    pub attention_mask: Vec<i32>,
    pub word_spans: Vec<[i32; 2]>,
    pub kept_token_ids: Vec<i32>,
}

pub struct MbpeV3 {
    data: BackingBytes,
    vocab: HashMap<String, i32>,
    byte_ids: [i32; 256],
    merge_count: usize,
    merges_off: usize,
    vals_off: usize,
}

impl MbpeV3 {
    pub fn open(raw: Vec<u8>) -> Result<Self, String> {
        Self::open_backing(BackingBytes::Owned(raw))
    }

    pub fn open_file(path: &Path) -> Result<Self, String> {
        Self::open_backing(BackingBytes::from_file(path)?)
    }

    pub fn open_backing(raw: BackingBytes) -> Result<Self, String> {
        if raw.len() < HEADER_BYTES || &raw[0..4] != MBPE_MAGIC {
            return Err("Invalid MBPE v3 header".to_string());
        }
        let version = read_u32_le(&raw, 4);
        if version != 3 {
            return Err(format!("Expected MBPE v3, got version {version}"));
        }
        let vocab_count = read_u32_le(&raw, 8);
        let entry_count = read_u32_le(&raw, 12);
        let merge_count = read_u32_le(&raw, 16);
        let pool_bytes = read_u32_le(&raw, 20) as usize;
        let merges_off = read_u32_le(&raw, 24) as usize;
        if vocab_count == 0 || vocab_count > MAX_VOCAB_BOUND {
            return Err(format!("Invalid MBPE v3 vocab_count: {vocab_count}"));
        }
        if entry_count > vocab_count {
            return Err(format!("Invalid MBPE v3 entry_count: {entry_count}"));
        }
        if merge_count > MAX_MERGE_COUNT {
            return Err(format!("Invalid MBPE v3 merge_count: {merge_count}"));
        }
        let ec = entry_count as usize;
        let mc = merge_count as usize;
        let entries_off = align4(HEADER_BYTES + pool_bytes);
        let offsets_off = entries_off + ec * 4;
        let entries_end = offsets_off + (ec + 1) * 4;
        if merges_off % 4 != 0 || merges_off < entries_end {
            return Err(format!("Invalid MBPE v3 merges_off: {merges_off}"));
        }
        let expected = merges_off + mc * (KEY_BYTES + VAL_BYTES);
        if raw.len() < expected {
            return Err(format!("Truncated MBPE v3 payload: {} < {expected}", raw.len()));
        }

        let mut vocab = HashMap::with_capacity(ec);
        let mut prev = read_u32_le(&raw, offsets_off) as usize;
        if prev != 0 {
            return Err(format!("Invalid initial MBPE v3 offset: {prev}"));
        }
        for i in 0..ec {
            let tid = read_u32_le(&raw, entries_off + i * 4);
            let nxt = read_u32_le(&raw, offsets_off + (i + 1) * 4) as usize;
            if tid >= vocab_count || nxt < prev || nxt > pool_bytes {
                return Err(format!("Corrupt MBPE v3 entry at {i}"));
            }
            let slice = &raw[HEADER_BYTES + prev..HEADER_BYTES + nxt];
            let s = match std::str::from_utf8(slice) {
                Ok(valid) => valid.to_owned(),
                Err(_) => String::from_utf8_lossy(slice).into_owned(),
            };
            vocab.insert(s, tid as i32);
            prev = nxt;
        }

        let mut byte_ids = [UNK_ID; 256];
        for b in 0u8..=255u8 {
            let key = format!("<0x{b:02X}>");
            if let Some(&tid) = vocab.get(&key) {
                byte_ids[b as usize] = tid;
            }
        }
        if byte_ids[0x09] == UNK_ID {
            if let Some(&tid) = vocab.get("\t") {
                byte_ids[0x09] = tid;
            }
        }

        Ok(Self {
            data: raw,
            vocab,
            byte_ids,
            merge_count: mc,
            merges_off,
            vals_off: merges_off + mc * KEY_BYTES,
        })
    }

    #[inline]
    fn lookup_merge(&self, left_id: i32, right_id: i32) -> Option<(u32, i32)> {
        if self.merge_count == 0 || left_id < 0 || right_id < 0 {
            return None;
        }
        let target = ((left_id as u64) << ID_BITS) | (right_id as u64);
        let mut lo: usize = 0;
        let mut hi: usize = self.merge_count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let k = read_u40_le(&self.data, self.merges_off + mid * KEY_BYTES);
            match k.cmp(&target) {
                std::cmp::Ordering::Equal => {
                    let v = read_u40_le(&self.data, self.vals_off + mid * VAL_BYTES);
                    return Some(((v >> ID_BITS) as u32, (v & ID_MASK) as i32));
                }
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
            }
        }
        None
    }

    fn encode_piece(&self, piece: &str) -> Vec<i32> {
        let mut ids = Vec::with_capacity(piece.len() * 2);
        let mut buf = [0u8; 4];
        for ch in piece.chars() {
            let s = ch.encode_utf8(&mut buf);
            if let Some(&tid) = self.vocab.get(s) {
                ids.push(tid);
            } else {
                for &b in s.as_bytes() {
                    ids.push(self.byte_ids[b as usize]);
                }
            }
        }
        while ids.len() >= 2 {
            let mut best_rank: Option<u32> = None;
            let mut best_pair = (0i32, 0i32);
            let mut best_merged = 0i32;
            for i in 0..(ids.len() - 1) {
                if let Some((rank, merged)) = self.lookup_merge(ids[i], ids[i + 1]) {
                    if best_rank.map_or(true, |br| rank < br) {
                        best_rank = Some(rank);
                        best_pair = (ids[i], ids[i + 1]);
                        best_merged = merged;
                    }
                }
            }
            if best_rank.is_none() {
                break;
            }
            let mut out = Vec::with_capacity(ids.len());
            let mut i = 0;
            while i < ids.len() {
                if i + 1 < ids.len() && ids[i] == best_pair.0 && ids[i + 1] == best_pair.1 {
                    out.push(best_merged);
                    i += 2;
                } else {
                    out.push(ids[i]);
                    i += 1;
                }
            }
            ids = out;
        }
        ids
    }

    pub fn encode_words(&self, words: &[String], token_ids: &[i32]) -> EncodedWords {
        let mut input_ids = Vec::with_capacity(SEQ_LEN);
        input_ids.push(BOS_ID);
        let mut word_spans = Vec::new();
        let mut kept_token_ids = Vec::new();
        let limit = SEQ_LEN - 1;
        let count = words.len().min(token_ids.len()).min(MAX_WORDS);

        for idx in 0..count {
            if input_ids.len() >= limit {
                break;
            }
            let norm = words[idx].nfc().collect::<String>().replace(' ', "\u{2581}");
            let pref = if norm.starts_with('\u{2581}') {
                norm
            } else {
                format!("\u{2581}{norm}")
            };

            let mut sub_ids = Vec::new();
            let p_chars: Vec<char> = pref.chars().collect();
            let mut pi = 0;
            while pi < p_chars.len() {
                let start_p = pi;
                if p_chars[pi] == '\u{2581}' {
                    pi += 1;
                }
                while pi < p_chars.len() && p_chars[pi] != '\u{2581}' {
                    pi += 1;
                }
                let piece: String = p_chars[start_p..pi].iter().collect();
                sub_ids.extend(self.encode_piece(&piece));
            }
            if sub_ids.is_empty() {
                continue;
            }
            let start = input_ids.len();
            for sid in sub_ids {
                if input_ids.len() >= limit {
                    break;
                }
                input_ids.push(sid);
            }
            let end = input_ids.len();
            if end > start {
                word_spans.push([start as i32, end as i32]);
                kept_token_ids.push(token_ids[idx]);
            }
        }
        input_ids.push(EOS_ID);
        let attn_len = input_ids.len();
        let mut attention_mask = vec![1i32; attn_len];
        attention_mask.resize(SEQ_LEN, 0);
        input_ids.resize(SEQ_LEN, PAD_ID);
        EncodedWords {
            input_ids,
            attention_mask,
            word_spans,
            kept_token_ids,
        }
    }
}
