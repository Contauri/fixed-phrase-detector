use std::path::Path;

use jni::objects::{JByteArray, JClass, JFloatArray, JIntArray, JString};
use jni::sys::{jint, jlong, jstring};
use jni::JNIEnv;

use crate::emb4::Emb4Table;
use crate::mbpe::MbpeV3;
use crate::stage1::Stage1Matcher;
use crate::unicode_norm::{clause_slice_for, norm_word, tokenize_surface, SurfaceToken};

fn throw_illegal_arg(env: &mut JNIEnv, msg: &str) {
    let _ = env.throw_new("java/lang/IllegalArgumentException", msg);
}

#[no_mangle]
pub extern "system" fn Java_app_contauri_mwe_NativeMweCore_normWord(
    mut env: JNIEnv,
    _cls: JClass,
    text: JString,
) -> jstring {
    let Ok(s): Result<String, _> = env.get_string(&text).map(Into::into) else {
        return std::ptr::null_mut();
    };
    let out = norm_word(&s);
    env.new_string(out).map(|j| j.into_raw()).unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub extern "system" fn Java_app_contauri_mwe_NativeMweCore_tokenizeSurfaceJson(
    mut env: JNIEnv,
    _cls: JClass,
    text: JString,
) -> jstring {
    let Ok(s): Result<String, _> = env.get_string(&text).map(Into::into) else {
        return std::ptr::null_mut();
    };
    let json = serde_json::to_string(&tokenize_surface(&s)).unwrap_or_else(|_| "[]".to_string());
    env.new_string(json).map(|j| j.into_raw()).unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub extern "system" fn Java_app_contauri_mwe_NativeMweCore_clauseSliceJson(
    mut env: JNIEnv,
    _cls: JClass,
    tokens_json: JString,
    tap_index: jint,
) -> jstring {
    let Ok(s): Result<String, _> = env.get_string(&tokens_json).map(Into::into) else {
        return std::ptr::null_mut();
    };
    let Ok(toks) = serde_json::from_str::<Vec<SurfaceToken>>(&s) else {
        throw_illegal_arg(&mut env, "Invalid tokens JSON");
        return std::ptr::null_mut();
    };
    let sl = clause_slice_for(&toks, tap_index);
    let json = serde_json::to_string(sl).unwrap_or_else(|_| "[]".to_string());
    env.new_string(json).map(|j| j.into_raw()).unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub extern "system" fn Java_app_contauri_mwe_NativeMweCore_stage1Open(
    mut env: JNIEnv,
    _cls: JClass,
    lang: JString,
    bytes: JByteArray,
) -> jlong {
    let Ok(lang_s): Result<String, _> = env.get_string(&lang).map(Into::into) else {
        return 0;
    };
    let Ok(raw) = env.convert_byte_array(&bytes) else {
        return 0;
    };
    match Stage1Matcher::open(&lang_s, &raw) {
        Ok(m) => Box::into_raw(Box::new(m)) as jlong,
        Err(err) => {
            throw_illegal_arg(&mut env, &err);
            0
        }
    }
}

#[no_mangle]
pub extern "system" fn Java_app_contauri_mwe_NativeMweCore_stage1OpenFile(
    mut env: JNIEnv,
    _cls: JClass,
    lang: JString,
    path: JString,
) -> jlong {
    let Ok(lang_s): Result<String, _> = env.get_string(&lang).map(Into::into) else {
        return 0;
    };
    let Ok(path_s): Result<String, _> = env.get_string(&path).map(Into::into) else {
        return 0;
    };
    match Stage1Matcher::open_file(&lang_s, Path::new(&path_s)) {
        Ok(m) => Box::into_raw(Box::new(m)) as jlong,
        Err(err) => {
            throw_illegal_arg(&mut env, &err);
            0
        }
    }
}

#[no_mangle]
pub unsafe extern "system" fn Java_app_contauri_mwe_NativeMweCore_stage1Free(
    _env: JNIEnv,
    _cls: JClass,
    handle: jlong,
) {
    if handle != 0 {
        drop(Box::from_raw(handle as *mut Stage1Matcher));
    }
}

#[no_mangle]
pub unsafe extern "system" fn Java_app_contauri_mwe_NativeMweCore_stage1MatchJson(
    mut env: JNIEnv,
    _cls: JClass,
    handle: jlong,
    tokens_json: JString,
) -> jstring {
    if handle == 0 {
        throw_illegal_arg(&mut env, "Null Stage1 handle");
        return std::ptr::null_mut();
    }
    let Ok(s): Result<String, _> = env.get_string(&tokens_json).map(Into::into) else {
        return std::ptr::null_mut();
    };
    let Ok(toks) = serde_json::from_str::<Vec<SurfaceToken>>(&s) else {
        throw_illegal_arg(&mut env, "Invalid tokens JSON");
        return std::ptr::null_mut();
    };
    let matcher = &*(handle as *const Stage1Matcher);
    let hits = matcher.match_tokens(&toks);
    let json = serde_json::to_string(&hits).unwrap_or_else(|_| "[]".to_string());
    env.new_string(json).map(|j| j.into_raw()).unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub extern "system" fn Java_app_contauri_mwe_NativeMweCore_mbpeOpen(
    mut env: JNIEnv,
    _cls: JClass,
    bytes: JByteArray,
) -> jlong {
    let Ok(raw) = env.convert_byte_array(&bytes) else {
        return 0;
    };
    match MbpeV3::open(raw) {
        Ok(m) => Box::into_raw(Box::new(m)) as jlong,
        Err(err) => {
            throw_illegal_arg(&mut env, &err);
            0
        }
    }
}

#[no_mangle]
pub extern "system" fn Java_app_contauri_mwe_NativeMweCore_mbpeOpenFile(
    mut env: JNIEnv,
    _cls: JClass,
    path: JString,
) -> jlong {
    let Ok(path_s): Result<String, _> = env.get_string(&path).map(Into::into) else {
        return 0;
    };
    match MbpeV3::open_file(Path::new(&path_s)) {
        Ok(m) => Box::into_raw(Box::new(m)) as jlong,
        Err(err) => {
            throw_illegal_arg(&mut env, &err);
            0
        }
    }
}

#[no_mangle]
pub unsafe extern "system" fn Java_app_contauri_mwe_NativeMweCore_mbpeFree(
    _env: JNIEnv,
    _cls: JClass,
    handle: jlong,
) {
    if handle != 0 {
        drop(Box::from_raw(handle as *mut MbpeV3));
    }
}

#[no_mangle]
pub unsafe extern "system" fn Java_app_contauri_mwe_NativeMweCore_mbpeEncodeWordsJson(
    mut env: JNIEnv,
    _cls: JClass,
    handle: jlong,
    words_json: JString,
    token_ids: JIntArray,
) -> jstring {
    if handle == 0 {
        throw_illegal_arg(&mut env, "Null MBPE handle");
        return std::ptr::null_mut();
    }
    let Ok(s): Result<String, _> = env.get_string(&words_json).map(Into::into) else {
        return std::ptr::null_mut();
    };
    let Ok(words) = serde_json::from_str::<Vec<String>>(&s) else {
        throw_illegal_arg(&mut env, "Invalid words JSON");
        return std::ptr::null_mut();
    };
    let Ok(count) = env.get_array_length(&token_ids) else {
        return std::ptr::null_mut();
    };
    if count as usize != words.len() {
        throw_illegal_arg(&mut env, "words and token_ids length mismatch");
        return std::ptr::null_mut();
    }
    let mut ids = vec![0i32; count as usize];
    if count > 0 && env.get_int_array_region(&token_ids, 0, &mut ids).is_err() {
        return std::ptr::null_mut();
    }
    let tok = &*(handle as *const MbpeV3);
    let enc = tok.encode_words(&words, &ids);
    let json = serde_json::to_string(&enc).unwrap_or_else(|_| "{}".to_string());
    env.new_string(json).map(|j| j.into_raw()).unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "system" fn Java_app_contauri_mwe_NativeMweCore_emb4Open(
    mut env: JNIEnv,
    _cls: JClass,
    bytes: JByteArray,
) -> jlong {
    let Ok(raw) = env.convert_byte_array(&bytes) else {
        return 0;
    };
    match Emb4Table::open(raw) {
        Ok(t) => Box::into_raw(Box::new(t)) as jlong,
        Err(err) => {
            throw_illegal_arg(&mut env, &err);
            0
        }
    }
}

#[no_mangle]
pub extern "system" fn Java_app_contauri_mwe_NativeMweCore_emb4OpenFile(
    mut env: JNIEnv,
    _cls: JClass,
    path: JString,
) -> jlong {
    let Ok(path_s): Result<String, _> = env.get_string(&path).map(Into::into) else {
        return 0;
    };
    match Emb4Table::open_file(Path::new(&path_s)) {
        Ok(t) => Box::into_raw(Box::new(t)) as jlong,
        Err(err) => {
            throw_illegal_arg(&mut env, &err);
            0
        }
    }
}

#[no_mangle]
pub unsafe extern "system" fn Java_app_contauri_mwe_NativeMweCore_emb4Free(
    _env: JNIEnv,
    _cls: JClass,
    handle: jlong,
) {
    if handle != 0 {
        drop(Box::from_raw(handle as *mut Emb4Table));
    }
}

#[no_mangle]
pub unsafe extern "system" fn Java_app_contauri_mwe_NativeMweCore_emb4HiddenSize(
    _env: JNIEnv,
    _cls: JClass,
    handle: jlong,
) -> jint {
    if handle == 0 {
        0
    } else {
        (*(handle as *const Emb4Table)).hidden_size as jint
    }
}

#[no_mangle]
pub unsafe extern "system" fn Java_app_contauri_mwe_NativeMweCore_emb4DequantizeFallback(
    mut env: JNIEnv,
    _cls: JClass,
    delta_handle: jlong,
    core_handle: jlong,
    token_id: jint,
    out: JFloatArray,
) -> jint {
    if delta_handle == 0 || core_handle == 0 {
        throw_illegal_arg(&mut env, "Null EMB4 handle");
        return -1;
    }
    let delta = &*(delta_handle as *const Emb4Table);
    let core = &*(core_handle as *const Emb4Table);
    if delta.hidden_size != core.hidden_size {
        throw_illegal_arg(&mut env, "EMB4 hidden_size mismatch");
        return -1;
    }
    let Ok(out_len) = env.get_array_length(&out) else {
        return -1;
    };
    if (out_len as usize) < delta.hidden_size {
        throw_illegal_arg(&mut env, "EMB4 out buffer too small");
        return -1;
    }
    let mut dst = vec![0f32; delta.hidden_size];
    delta.dequantize_token_with_fallback(token_id, core, &mut dst);
    if env.set_float_array_region(&out, 0, &dst).is_err() {
        return -1;
    }
    0
}

#[no_mangle]
pub unsafe extern "system" fn Java_app_contauri_mwe_NativeMweCore_emb4EmbedSequence(
    mut env: JNIEnv,
    _cls: JClass,
    delta_handle: jlong,
    core_handle: jlong,
    input_ids: JIntArray,
    out: JFloatArray,
) -> jint {
    if delta_handle == 0 || core_handle == 0 {
        throw_illegal_arg(&mut env, "Null EMB4 handle");
        return -1;
    }
    let Ok(seq_len) = env.get_array_length(&input_ids) else {
        return -1;
    };
    let seq_len = seq_len as usize;
    let delta = &*(delta_handle as *const Emb4Table);
    let core = &*(core_handle as *const Emb4Table);
    if delta.hidden_size != core.hidden_size {
        throw_illegal_arg(&mut env, "EMB4 hidden_size mismatch");
        return -1;
    }
    let Ok(out_len) = env.get_array_length(&out) else {
        return -1;
    };
    let Some(need) = seq_len.checked_mul(delta.hidden_size) else {
        throw_illegal_arg(&mut env, "EMB4 output size overflow");
        return -1;
    };
    if (out_len as usize) < need {
        throw_illegal_arg(&mut env, "EMB4 out buffer too small");
        return -1;
    }
    let mut ids = vec![0i32; seq_len];
    if seq_len > 0 && env.get_int_array_region(&input_ids, 0, &mut ids).is_err() {
        return -1;
    }
    let mut dst = vec![0f32; need];
    delta.embed_sequence_with_fallback(&ids, core, &mut dst);
    if need > 0 && env.set_float_array_region(&out, 0, &dst).is_err() {
        return -1;
    }
    0
}
