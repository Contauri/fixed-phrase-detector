use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::path::Path;
use std::slice;

use crate::emb4::Emb4Table;
use crate::mbpe::MbpeV3;
use crate::stage1::Stage1Matcher;
use crate::unicode_norm::{clause_slice_for, norm_word, tokenize_surface, SurfaceToken};

fn to_c_string(s: String) -> *mut c_char {
    CString::new(s).unwrap_or_default().into_raw()
}

#[no_mangle]
pub unsafe extern "C" fn mwe_string_free(ptr: *mut c_char) {
    if !ptr.is_null() {
        drop(CString::from_raw(ptr));
    }
}

#[no_mangle]
pub unsafe extern "C" fn mwe_norm_word(text: *const c_char) -> *mut c_char {
    if text.is_null() {
        return std::ptr::null_mut();
    }
    let s = CStr::from_ptr(text).to_string_lossy();
    to_c_string(norm_word(&s))
}

#[no_mangle]
pub unsafe extern "C" fn mwe_tokenize_surface_json(text: *const c_char) -> *mut c_char {
    if text.is_null() {
        return std::ptr::null_mut();
    }
    let s = CStr::from_ptr(text).to_string_lossy();
    let toks = tokenize_surface(&s);
    to_c_string(serde_json::to_string(&toks).unwrap_or_else(|_| "[]".to_string()))
}

#[no_mangle]
pub unsafe extern "C" fn mwe_clause_slice_json(tokens_json: *const c_char, tap_index: i32) -> *mut c_char {
    if tokens_json.is_null() {
        return std::ptr::null_mut();
    }
    let s = CStr::from_ptr(tokens_json).to_string_lossy();
    let Ok(toks) = serde_json::from_str::<Vec<SurfaceToken>>(&s) else {
        return std::ptr::null_mut();
    };
    let sl = clause_slice_for(&toks, tap_index);
    to_c_string(serde_json::to_string(sl).unwrap_or_else(|_| "[]".to_string()))
}

#[no_mangle]
pub unsafe extern "C" fn mwe_stage1_open(
    lang: *const c_char,
    bytes: *const u8,
    len: usize,
) -> *mut Stage1Matcher {
    if lang.is_null() || bytes.is_null() || len == 0 {
        return std::ptr::null_mut();
    }
    let lang_s = CStr::from_ptr(lang).to_string_lossy();
    let raw = slice::from_raw_parts(bytes, len);
    match Stage1Matcher::open(&lang_s, raw) {
        Ok(m) => Box::into_raw(Box::new(m)),
        Err(_) => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn mwe_stage1_open_file(
    lang: *const c_char,
    path: *const c_char,
) -> *mut Stage1Matcher {
    if lang.is_null() || path.is_null() {
        return std::ptr::null_mut();
    }
    let Ok(lang_s) = CStr::from_ptr(lang).to_str() else {
        return std::ptr::null_mut();
    };
    let Ok(path_s) = CStr::from_ptr(path).to_str() else {
        return std::ptr::null_mut();
    };
    match Stage1Matcher::open_file(lang_s, Path::new(path_s)) {
        Ok(m) => Box::into_raw(Box::new(m)),
        Err(_) => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn mwe_stage1_free(handle: *mut Stage1Matcher) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

#[no_mangle]
pub unsafe extern "C" fn mwe_stage1_match_tokens_json(
    handle: *const Stage1Matcher,
    tokens_json: *const c_char,
) -> *mut c_char {
    if handle.is_null() || tokens_json.is_null() {
        return std::ptr::null_mut();
    }
    let s = CStr::from_ptr(tokens_json).to_string_lossy();
    let Ok(toks) = serde_json::from_str::<Vec<SurfaceToken>>(&s) else {
        return std::ptr::null_mut();
    };
    let hits = (*handle).match_tokens(&toks);
    to_c_string(serde_json::to_string(&hits).unwrap_or_else(|_| "[]".to_string()))
}

#[no_mangle]
pub unsafe extern "C" fn mwe_mbpe_open(bytes: *const u8, len: usize) -> *mut MbpeV3 {
    if bytes.is_null() || len == 0 {
        return std::ptr::null_mut();
    }
    let raw = slice::from_raw_parts(bytes, len).to_vec();
    match MbpeV3::open(raw) {
        Ok(t) => Box::into_raw(Box::new(t)),
        Err(_) => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn mwe_mbpe_open_file(path: *const c_char) -> *mut MbpeV3 {
    if path.is_null() {
        return std::ptr::null_mut();
    }
    let Ok(path_s) = CStr::from_ptr(path).to_str() else {
        return std::ptr::null_mut();
    };
    match MbpeV3::open_file(Path::new(path_s)) {
        Ok(t) => Box::into_raw(Box::new(t)),
        Err(_) => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn mwe_mbpe_free(handle: *mut MbpeV3) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

#[no_mangle]
pub unsafe extern "C" fn mwe_mbpe_encode_words_json(
    handle: *const MbpeV3,
    words_json: *const c_char,
    token_ids: *const i32,
    count: usize,
) -> *mut c_char {
    if handle.is_null() || words_json.is_null() || (count > 0 && token_ids.is_null()) {
        return std::ptr::null_mut();
    }
    let s = CStr::from_ptr(words_json).to_string_lossy();
    let Ok(words) = serde_json::from_str::<Vec<String>>(&s) else {
        return std::ptr::null_mut();
    };
    let tids = if count == 0 {
        &[][..]
    } else {
        slice::from_raw_parts(token_ids, count)
    };
    let enc = (*handle).encode_words(&words, tids);
    to_c_string(serde_json::to_string(&enc).unwrap_or_else(|_| "{}".to_string()))
}

#[no_mangle]
pub unsafe extern "C" fn mwe_emb4_open(bytes: *const u8, len: usize) -> *mut Emb4Table {
    if bytes.is_null() || len == 0 {
        return std::ptr::null_mut();
    }
    let raw = slice::from_raw_parts(bytes, len).to_vec();
    match Emb4Table::open(raw) {
        Ok(t) => Box::into_raw(Box::new(t)),
        Err(_) => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn mwe_emb4_open_file(path: *const c_char) -> *mut Emb4Table {
    if path.is_null() {
        return std::ptr::null_mut();
    }
    let Ok(path_s) = CStr::from_ptr(path).to_str() else {
        return std::ptr::null_mut();
    };
    match Emb4Table::open_file(Path::new(path_s)) {
        Ok(t) => Box::into_raw(Box::new(t)),
        Err(_) => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn mwe_emb4_free(handle: *mut Emb4Table) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

#[no_mangle]
pub unsafe extern "C" fn mwe_emb4_hidden_size(handle: *const Emb4Table) -> usize {
    if handle.is_null() {
        0
    } else {
        (*handle).hidden_size
    }
}

#[no_mangle]
pub unsafe extern "C" fn mwe_emb4_dequantize_fallback(
    delta: *const Emb4Table,
    core: *const Emb4Table,
    token_id: i32,
    out: *mut f32,
    out_len: usize,
) -> i32 {
    if delta.is_null() || core.is_null() || out.is_null() {
        return -1;
    }
    let h = (*delta).hidden_size;
    if out_len < h || (*core).hidden_size != h {
        return -1;
    }
    let dst = slice::from_raw_parts_mut(out, h);
    (*delta).dequantize_token_with_fallback(token_id, &*core, dst);
    0
}

#[no_mangle]
pub unsafe extern "C" fn mwe_emb4_embed_sequence(
    delta: *const Emb4Table,
    core: *const Emb4Table,
    input_ids: *const i32,
    seq_len: usize,
    out: *mut f32,
    out_len: usize,
) -> i32 {
    if delta.is_null() || core.is_null() || input_ids.is_null() || out.is_null() {
        return -1;
    }
    let h = (*delta).hidden_size;
    if out_len < seq_len * h || (*core).hidden_size != h {
        return -1;
    }
    let ids = slice::from_raw_parts(input_ids, seq_len);
    let dst = slice::from_raw_parts_mut(out, seq_len * h);
    (*delta).embed_sequence_with_fallback(ids, &*core, dst);
    0
}
