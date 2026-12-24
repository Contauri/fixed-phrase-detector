#!/usr/bin/env python3
"""Parity tests between the Rust mwe_core library and the pure-Python reference."""

from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "train"))

from emb4_binary import Emb4Reader, compile_emb4_bytes  # noqa: E402
from mbpe_tokenizer import StandaloneMbpeTokenizer  # noqa: E402
from mbpe_v3 import compile_mbpe_v3_bytes  # noqa: E402
from native_core import NativeMweCore, _default_lib_path  # noqa: E402
from stage1_binary import Mwe1Reader, compile_language_slice, write_mwe1_bundle  # noqa: E402
from stage1_matcher import (  # noqa: E402
    BinaryStage1Matcher,
    FLEX_REVERSIBLE_LANGS,
    clause_slice_for,
    norm_word,
    tokenize_surface,
)


@unittest.skipIf(_default_lib_path() is None, "libmwe_core not built (set MWE_CORE_LIB or run cargo build --release)")
class TestNativeCoreParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.core = NativeMweCore()

    def test_norm_word_and_surface_tokenization_parity(self) -> None:
        samples = [
            "He had given up attending to matters of practical importance; he had lost all desire to do so.",
            "He\u2019d come up with a plan and took it for granted.",
            "W kaz\u0307dym razie moz\u0307e juz\u0307 przyszedl, zdaje sie\u0328, z\u0307e ma racje\u0328.",
            "Он при\u0301нял уча\u0301стие в 2026-12-24!",
            "d\u2019accord l\u2019homme, café, İstanbul, 3.14/2",
            "Va marxar adonant-se de l'error que havia com\u00e8s.",
        ]
        for txt in samples:
            self.assertEqual(self.core.tokenize_surface(txt), tokenize_surface(txt), txt)
            for tok in tokenize_surface(txt):
                self.assertEqual(self.core.norm_word(tok["form"]), norm_word(tok["form"]), tok["form"])
        semi = tokenize_surface(samples[0])
        tap = next(i for i, t in enumerate(semi) if t["form"] == "given")
        self.assertEqual(self.core.clause_slice_for(semi, tap), clause_slice_for(semi, tap))

    def test_stage1_mbpe_emb4_synthetic_parity(self) -> None:
        lex_en = {
            "contiguous": [
                {"tokens": ["give", "up"], "tier": "phrasal_verb", "canonical": "give up", "idiom_ratio": 0.9},
                {"tokens": ["at", "any", "rate"], "tier": "idiomatic", "canonical": "at any rate", "idiom_ratio": 1.0},
            ],
            "separable_frames": [
                {"verb_lemma": "turn", "particle": "off", "canonical": "turn off", "max_gap": 4, "tier": "phrasal_verb", "idiom_ratio": 0.8},
            ],
            "slot_templates": [
                {"pattern": ["take", "GAP", "for", "granted"], "canonical": "take for granted", "tier": "idiomatic", "idiom_ratio": 0.95},
            ],
            "reflexive_frames": [],
            "flex_frames": [],
        }
        sl = compile_language_slice("en", lex_en, {"given": ["give"], "took": ["take"], "turned": ["turn"]}, set(), set(), FLEX_REVERSIBLE_LANGS)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "en.bin"
            write_mwe1_bundle(p, {"en": sl})
            raw = p.read_bytes()
            py_m = BinaryStage1Matcher("en", Mwe1Reader(p).slice_for("en"))
            rs_m = self.core.open_stage1("en", raw)
            for txt in (
                "He had given up and took it for granted.",
                "She turned the bright light off at any rate.",
            ):
                toks = tokenize_surface(txt)
                self.assertEqual(rs_m.match_tokens(toks), py_m.match_tokens(toks), txt)

            # MBPE v3 parity
            vocab = [b"<pad>", b"</s>", b"<s>", b"<unk>", b"\xe2\x96\x81", b"a", b"b", b"\xe2\x96\x81a", b"\xe2\x96\x81ab", b"<0x0A>"]
            pool = b"".join(vocab)
            offs = [0]
            for v in vocab:
                offs.append(offs[-1] + len(v))
            merges = struct.pack("<III", 4, 5, 7) + struct.pack("<III", 7, 6, 8)
            v1 = struct.pack("<4sIIII", b"MBPE", 1, len(vocab), 2, len(pool)) + pool + struct.pack(f"<{len(offs)}I", *offs) + merges
            v3 = compile_mbpe_v3_bytes(v1)
            bp = Path(tmp) / "mwe_bpe.bin"
            bp.write_bytes(v3)
            py_tok = StandaloneMbpeTokenizer(bp)
            rs_tok = self.core.open_mbpe(v3)
            words = ["ab", "a", "b"]
            tids = [1, 2, 3]
            self.assertEqual(list(rs_tok.encode_words(words, tids)), list(py_tok.encode_words(words, tids)))

            # EMB4 v1 parity
            core_raw = compile_emb4_bytes([0, 3, 10], [[0.0] * 32, [0.25] * 32, [-0.5] * 32], unk_token_id=3, block_size=32)
            delta_raw = compile_emb4_bytes([3, 42], [[0.25] * 32, [0.75] * 32], unk_token_id=3, block_size=32)
            py_core = Emb4Reader(core_raw)
            py_delta = Emb4Reader(delta_raw)
            rs_core = self.core.open_emb4(core_raw)
            rs_delta = self.core.open_emb4(delta_raw)
            for tid in (0, 3, 10, 42, 999999):
                got = rs_delta.dequantize_token_with_fallback(tid, rs_core)
                exp = py_delta.dequantize_token_with_fallback_list(tid, py_core)
                self.assertEqual(len(got), len(exp))
                self.assertLess(max(abs(a - b) for a, b in zip(got, exp)), 1e-6)

            # File-backed mmap loader parity and empty/missing file refusals
            core_p = Path(tmp) / "emb_core.bin"
            delta_p = Path(tmp) / "emb.bin"
            core_p.write_bytes(core_raw)
            delta_p.write_bytes(delta_raw)
            rs_m_file = self.core.open_stage1_file("en", p)
            rs_tok_file = self.core.open_mbpe_file(bp)
            rs_core_file = self.core.open_emb4_file(core_p)
            rs_delta_file = self.core.open_emb4_file(delta_p)
            toks = tokenize_surface("She turned the bright light off at any rate.")
            self.assertEqual(rs_m_file.match_tokens(toks), py_m.match_tokens(toks))
            self.assertEqual(list(rs_tok_file.encode_words(words, tids)), list(py_tok.encode_words(words, tids)))
            for tid in (0, 3, 10, 42, 999999):
                got = rs_delta_file.dequantize_token_with_fallback(tid, rs_core_file)
                exp = py_delta.dequantize_token_with_fallback_list(tid, py_core)
                self.assertLess(max(abs(a - b) for a, b in zip(got, exp)), 1e-6)
            empty_p = Path(tmp) / "empty.bin"
            empty_p.write_bytes(b"")
            missing_p = Path(tmp) / "missing.bin"
            for bad in (empty_p, missing_p):
                with self.assertRaises(ValueError):
                    self.core.open_stage1_file("en", bad)
                with self.assertRaises(ValueError):
                    self.core.open_mbpe_file(bad)
                with self.assertRaises(ValueError):
                    self.core.open_emb4_file(bad)

    def test_real_book_smoke_json_tokenization(self) -> None:
        cases = json.loads((REPO_ROOT / "eval" / "real_book_smoke.json").read_text(encoding="utf-8"))
        for case in cases:
            txt = case["text"]
            self.assertEqual(self.core.tokenize_surface(txt), tokenize_surface(txt), case["id"])


if __name__ == "__main__":
    unittest.main()
