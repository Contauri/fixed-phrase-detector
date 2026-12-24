#!/usr/bin/env python3
"""Optional ctypes binding to the shared Rust mwe_core library."""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path


def _default_lib_path() -> Path | None:
    env = os.environ.get("MWE_CORE_LIB", "").strip()
    if env:
        p = Path(env)
        return p if p.is_file() else None
    root = Path(__file__).resolve().parent.parent / "native" / "mwe-core" / "target" / "release"
    for name in ("libmwe_core.dylib", "libmwe_core.so", "mwe_core.dll"):
        p = root / name
        if p.is_file():
            return p
    return None


class NativeMweCore:
    """Thin ctypes wrapper exposing norm_word, tokenize_surface, clause_slice, Stage1, MBPE v3, and EMB4 v1."""

    def __init__(self, lib_path: Path | None = None) -> None:
        path = lib_path if lib_path is not None else _default_lib_path()
        if path is None or not path.is_file():
            raise FileNotFoundError("libmwe_core not found (build native/mwe-core or set MWE_CORE_LIB)")
        self.lib_path = path
        lib = ctypes.CDLL(str(path))
        self.lib = lib

        lib.mwe_string_free.argtypes = [ctypes.c_void_p]
        lib.mwe_string_free.restype = None

        lib.mwe_norm_word.argtypes = [ctypes.c_char_p]
        lib.mwe_norm_word.restype = ctypes.c_void_p

        lib.mwe_tokenize_surface_json.argtypes = [ctypes.c_char_p]
        lib.mwe_tokenize_surface_json.restype = ctypes.c_void_p

        lib.mwe_clause_slice_json.argtypes = [ctypes.c_char_p, ctypes.c_int32]
        lib.mwe_clause_slice_json.restype = ctypes.c_void_p

        lib.mwe_stage1_open.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t]
        lib.mwe_stage1_open.restype = ctypes.c_void_p
        lib.mwe_stage1_open_file.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        lib.mwe_stage1_open_file.restype = ctypes.c_void_p
        lib.mwe_stage1_free.argtypes = [ctypes.c_void_p]
        lib.mwe_stage1_free.restype = None
        lib.mwe_stage1_match_tokens_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.mwe_stage1_match_tokens_json.restype = ctypes.c_void_p

        lib.mwe_mbpe_open.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.mwe_mbpe_open.restype = ctypes.c_void_p
        lib.mwe_mbpe_open_file.argtypes = [ctypes.c_char_p]
        lib.mwe_mbpe_open_file.restype = ctypes.c_void_p
        lib.mwe_mbpe_free.argtypes = [ctypes.c_void_p]
        lib.mwe_mbpe_free.restype = None
        lib.mwe_mbpe_encode_words_json.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_size_t,
        ]
        lib.mwe_mbpe_encode_words_json.restype = ctypes.c_void_p

        lib.mwe_emb4_open.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.mwe_emb4_open.restype = ctypes.c_void_p
        lib.mwe_emb4_open_file.argtypes = [ctypes.c_char_p]
        lib.mwe_emb4_open_file.restype = ctypes.c_void_p
        lib.mwe_emb4_free.argtypes = [ctypes.c_void_p]
        lib.mwe_emb4_free.restype = None
        lib.mwe_emb4_hidden_size.argtypes = [ctypes.c_void_p]
        lib.mwe_emb4_hidden_size.restype = ctypes.c_size_t
        lib.mwe_emb4_dequantize_fallback.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
        ]
        lib.mwe_emb4_dequantize_fallback.restype = ctypes.c_int32
        lib.mwe_emb4_embed_sequence.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
        ]
        lib.mwe_emb4_embed_sequence.restype = ctypes.c_int32

    def _take_str(self, ptr: int | None) -> str:
        if not ptr:
            raise RuntimeError("Native mwe_core returned null")
        try:
            return ctypes.string_at(ptr).decode("utf-8")
        finally:
            self.lib.mwe_string_free(ptr)

    def norm_word(self, text: str) -> str:
        return self._take_str(self.lib.mwe_norm_word(text.encode("utf-8")))

    def tokenize_surface(self, text: str) -> list[dict]:
        return json.loads(self._take_str(self.lib.mwe_tokenize_surface_json(text.encode("utf-8"))))

    def clause_slice_for(self, tokens: list[dict], tap_index: int) -> list[dict]:
        payload = json.dumps(tokens, ensure_ascii=False).encode("utf-8")
        return json.loads(self._take_str(self.lib.mwe_clause_slice_json(payload, tap_index)))

    def open_stage1(self, lang: str, raw: bytes) -> "NativeStage1":
        buf = ctypes.create_string_buffer(raw, len(raw))
        handle = self.lib.mwe_stage1_open(lang.encode("ascii"), buf, len(raw))
        if not handle:
            raise ValueError(f"Native mwe_stage1_open failed for {lang}")
        return NativeStage1(self, handle)

    def open_stage1_file(self, lang: str, path: Path) -> "NativeStage1":
        handle = self.lib.mwe_stage1_open_file(lang.encode("ascii"), str(path).encode("utf-8"))
        if not handle:
            raise ValueError(f"Native mwe_stage1_open_file failed for {lang} at {path}")
        return NativeStage1(self, handle)

    def open_mbpe(self, raw: bytes) -> "NativeMbpe":
        buf = ctypes.create_string_buffer(raw, len(raw))
        handle = self.lib.mwe_mbpe_open(buf, len(raw))
        if not handle:
            raise ValueError("Native mwe_mbpe_open failed")
        return NativeMbpe(self, handle)

    def open_mbpe_file(self, path: Path) -> "NativeMbpe":
        handle = self.lib.mwe_mbpe_open_file(str(path).encode("utf-8"))
        if not handle:
            raise ValueError(f"Native mwe_mbpe_open_file failed for {path}")
        return NativeMbpe(self, handle)

    def open_emb4(self, raw: bytes) -> "NativeEmb4":
        buf = ctypes.create_string_buffer(raw, len(raw))
        handle = self.lib.mwe_emb4_open(buf, len(raw))
        if not handle:
            raise ValueError("Native mwe_emb4_open failed")
        return NativeEmb4(self, handle)

    def open_emb4_file(self, path: Path) -> "NativeEmb4":
        handle = self.lib.mwe_emb4_open_file(str(path).encode("utf-8"))
        if not handle:
            raise ValueError(f"Native mwe_emb4_open_file failed for {path}")
        return NativeEmb4(self, handle)


class NativeStage1:
    def __init__(self, core: NativeMweCore, handle: int) -> None:
        self._core = core
        self._handle = handle

    def match_tokens(self, tokens: list[dict]) -> list[dict]:
        payload = json.dumps(tokens, ensure_ascii=False).encode("utf-8")
        return json.loads(self._core._take_str(self._core.lib.mwe_stage1_match_tokens_json(self._handle, payload)))

    def close(self) -> None:
        if self._handle:
            self._core.lib.mwe_stage1_free(self._handle)
            self._handle = 0

    def __del__(self) -> None:
        self.close()


class NativeMbpe:
    def __init__(self, core: NativeMweCore, handle: int) -> None:
        self._core = core
        self._handle = handle

    def encode_words(self, words: list[str], token_ids: list[int]) -> tuple[list[int], list[int], list[list[int]], list[int]]:
        n = min(len(words), len(token_ids))
        arr = (ctypes.c_int32 * max(1, n))(*token_ids[:n])
        payload = json.dumps(words[:n], ensure_ascii=False).encode("utf-8")
        res = json.loads(self._core._take_str(self._core.lib.mwe_mbpe_encode_words_json(self._handle, payload, arr, n)))
        return res["input_ids"], res["attention_mask"], res["word_spans"], res["kept_token_ids"]

    def close(self) -> None:
        if self._handle:
            self._core.lib.mwe_mbpe_free(self._handle)
            self._handle = 0

    def __del__(self) -> None:
        self.close()


class NativeEmb4:
    def __init__(self, core: NativeMweCore, handle: int) -> None:
        self._core = core
        self._handle = handle
        self.hidden_size = int(core.lib.mwe_emb4_hidden_size(handle))

    def dequantize_token_with_fallback(self, token_id: int, fallback: "NativeEmb4") -> list[float]:
        out = (ctypes.c_float * self.hidden_size)()
        rc = self._core.lib.mwe_emb4_dequantize_fallback(self._handle, fallback._handle, int(token_id), out, self.hidden_size)
        if rc != 0:
            raise RuntimeError(f"mwe_emb4_dequantize_fallback failed with rc={rc}")
        return list(out)

    def embed_sequence_with_fallback(self, input_ids: list[int], fallback: "NativeEmb4") -> list[float]:
        n = len(input_ids)
        ids = (ctypes.c_int32 * n)(*input_ids)
        out_len = n * self.hidden_size
        out = (ctypes.c_float * out_len)()
        rc = self._core.lib.mwe_emb4_embed_sequence(self._handle, fallback._handle, ids, n, out, out_len)
        if rc != 0:
            raise RuntimeError(f"mwe_emb4_embed_sequence failed with rc={rc}")
        return list(out)

    def close(self) -> None:
        if self._handle:
            self._core.lib.mwe_emb4_free(self._handle)
            self._handle = 0

    def __del__(self) -> None:
        self.close()
