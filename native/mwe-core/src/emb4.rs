use std::path::Path;

use crate::backing::BackingBytes;
use crate::mwe1::{read_u16_le, read_u32_le};

const EMB4_MAGIC: &[u8; 4] = b"EMB4";
const EMB4_VERSION: u32 = 1;
const HEADER_BYTES: usize = 32;

/// Pure-Rust IEEE-754 binary16 -> binary32 conversion.
#[inline]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    let out_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = -1i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            let e_f32 = ((127 - 15 + 1 + e) as u32) << 23;
            sign | e_f32 | ((m & 0x03FF) << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(out_bits)
}

pub struct Emb4Table {
    data: BackingBytes,
    pub vocab_count: usize,
    pub hidden_size: usize,
    pub block_size: usize,
    pub unk_row_idx: usize,
    token_ids_off: usize,
    data_off: usize,
    blocks_per_row: usize,
    block_bytes: usize,
    row_bytes: usize,
}

impl Emb4Table {
    pub fn open(raw: Vec<u8>) -> Result<Self, String> {
        Self::open_backing(BackingBytes::Owned(raw))
    }

    pub fn open_file(path: &Path) -> Result<Self, String> {
        Self::open_backing(BackingBytes::from_file(path)?)
    }

    pub fn open_backing(raw: BackingBytes) -> Result<Self, String> {
        if raw.len() < HEADER_BYTES || &raw[0..4] != EMB4_MAGIC {
            return Err("Invalid EMB4 header".to_string());
        }
        let version = read_u32_le(&raw, 4);
        if version != EMB4_VERSION {
            return Err(format!("Unsupported EMB4 version: {version}"));
        }
        let vocab_count = read_u32_le(&raw, 8) as usize;
        let hidden_size = read_u32_le(&raw, 12) as usize;
        let block_size = read_u32_le(&raw, 16) as usize;
        let unk_row_idx = read_u32_le(&raw, 20) as usize;
        let token_ids_off = read_u32_le(&raw, 24) as usize;
        let data_off = read_u32_le(&raw, 28) as usize;

        if vocab_count == 0
            || hidden_size == 0
            || block_size == 0
            || hidden_size % block_size != 0
            || block_size % 2 != 0
            || unk_row_idx >= vocab_count
            || token_ids_off < HEADER_BYTES
            || data_off < token_ids_off + vocab_count * 4
        {
            return Err("Invalid EMB4 header fields".to_string());
        }
        let blocks_per_row = hidden_size / block_size;
        let block_bytes = 2 + block_size / 2;
        let row_bytes = blocks_per_row * block_bytes;
        let expected = data_off
            .checked_add(vocab_count * row_bytes)
            .ok_or_else(|| "EMB4 size overflow".to_string())?;
        if raw.len() < expected {
            return Err(format!("Truncated EMB4 payload: {} < {expected}", raw.len()));
        }
        let mut prev_id: i64 = -1;
        for i in 0..vocab_count {
            let tid = read_u32_le(&raw, token_ids_off + i * 4) as i64;
            if tid <= prev_id {
                return Err(format!("EMB4 token_ids not ascending at {i}"));
            }
            prev_id = tid;
        }
        Ok(Self {
            data: raw,
            vocab_count,
            hidden_size,
            block_size,
            unk_row_idx,
            token_ids_off,
            data_off,
            blocks_per_row,
            block_bytes,
            row_bytes,
        })
    }

    pub fn row_for_token_or_none(&self, token_id: i32) -> Option<usize> {
        if token_id < 0 {
            return None;
        }
        let target = token_id as u32;
        let mut lo = 0;
        let mut hi = self.vocab_count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let tid = read_u32_le(&self.data, self.token_ids_off + mid * 4);
            match tid.cmp(&target) {
                std::cmp::Ordering::Equal => return Some(mid),
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
            }
        }
        None
    }

    #[inline]
    pub fn dequantize_row_into(&self, row_idx: usize, dst: &mut [f32]) {
        let base = self.data_off + row_idx * self.row_bytes;
        let half = self.block_size / 2;
        for b in 0..self.blocks_per_row {
            let boff = base + b * self.block_bytes;
            let scale = f16_bits_to_f32(read_u16_le(&self.data, boff));
            let d = b * self.block_size;
            for k in 0..half {
                let byte = self.data[boff + 2 + k];
                let q0 = ((byte & 0x0F) as i32) - 8;
                let q1 = (((byte >> 4) & 0x0F) as i32) - 8;
                dst[d + 2 * k] = (q0 as f32) * scale;
                dst[d + 2 * k + 1] = (q1 as f32) * scale;
            }
        }
    }

    pub fn dequantize_token_with_fallback(&self, token_id: i32, fallback: &Emb4Table, dst: &mut [f32]) {
        if let Some(row) = self.row_for_token_or_none(token_id) {
            self.dequantize_row_into(row, dst);
        } else if let Some(row) = fallback.row_for_token_or_none(token_id) {
            fallback.dequantize_row_into(row, dst);
        } else {
            fallback.dequantize_row_into(fallback.unk_row_idx, dst);
        }
    }

    pub fn embed_sequence_with_fallback(&self, input_ids: &[i32], fallback: &Emb4Table, dst: &mut [f32]) {
        let h = self.hidden_size;
        for (pos, &tid) in input_ids.iter().enumerate() {
            let start = pos * h;
            self.dequantize_token_with_fallback(tid, fallback, &mut dst[start..start + h]);
        }
    }
}
