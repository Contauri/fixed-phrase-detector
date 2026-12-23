#!/usr/bin/env python3
"""Unit tests for MWE1 v1, EMB4 v1, Stage 1 morphosyntax, thresholds, and decoder."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "train"))
sys.path.insert(0, str(REPO_ROOT / "tool"))

from emb4_binary import Emb4Reader, compile_emb4_bytes, verify_emb4_bytes  # noqa: E402
from stage1_binary import Mwe1Reader, compile_language_slice, verify_mwe1_bytes, write_mwe1_bundle  # noqa: E402
from stage1_matcher import BinaryStage1Matcher, FLEX_REVERSIBLE_LANGS, tokenize_surface  # noqa: E402

verify_mod = __import__("verify-release-pack")


class TestStage1Emb4AndConfig(unittest.TestCase):
    def test_thresholds_schema_covers_all_12_languages(self) -> None:
        thresh = json.loads((REPO_ROOT / "config" / "thresholds.json").read_text(encoding="utf-8"))
        self.assertEqual(thresh["schema_version"], 5)
        self.assertEqual(thresh["seq_len"], 64)
        self.assertEqual(thresh["max_words"], 48)
        self.assertEqual(thresh["max_cands"], 16)
        self.assertEqual(thresh["struct_feat_dim"], 15)
        self.assertEqual(thresh["hidden_size"], 384)
        for lang in verify_mod.ALL_12:
            cfg = thresh["per_lang"][lang]
            self.assertIn("s1_th", cfg)
            self.assertIn("ov_th", cfg)
            self.assertIsInstance(cfg["use_ov"], bool)

    def test_emb4_roundtrip_unk_fallback_and_corruption_refusal(self) -> None:
        token_ids = [0, 3, 42]
        rows = [
            [0.0] * 32,
            [0.5 * ((i % 4) - 1.5) for i in range(32)],
            [1.0 if i % 2 == 0 else -1.0 for i in range(32)],
        ]
        raw = compile_emb4_bytes(token_ids, rows, unk_token_id=3, block_size=32)
        info = verify_emb4_bytes(raw)
        self.assertEqual(info["vocabCount"], 3)
        self.assertEqual(info["hiddenSize"], 32)
        self.assertEqual(info["unkRowIdx"], 1)

        reader = Emb4Reader(raw)
        self.assertEqual(reader.row_for_token(0), 0)
        self.assertEqual(reader.row_for_token(3), 1)
        self.assertEqual(reader.row_for_token(42), 2)
        self.assertEqual(reader.row_for_token(999999), 1)
        self.assertEqual(reader.row_for_token(-1), 1)
        got_unk = reader.dequantize_token_list(999999)
        self.assertEqual(got_unk, reader.dequantize_token_list(3))
        got_42 = reader.dequantize_token_list(42)
        for a, b in zip(got_42, rows[2]):
            self.assertAlmostEqual(a, b, delta=0.05)

        bad_magic = b"X" + raw[1:]
        with self.assertRaises(ValueError):
            verify_emb4_bytes(bad_magic)
        with self.assertRaises(ValueError):
            verify_emb4_bytes(raw[:-1])
        with self.assertRaises(ValueError):
            compile_emb4_bytes([3, 3], rows[:2], unk_token_id=3, block_size=32)

    def test_mwe1_round_trip_and_flags(self) -> None:
        lex_en = {
            "contiguous": [
                {"tokens": ["by", "the", "way"], "tier": "idiomatic", "canonical": "by the way", "idiom_ratio": 0.9},
                {"tokens": ["in", "fact"], "tier": "functional", "canonical": "in fact", "idiom_ratio": 0.1},
            ],
            "separable_frames": [
                {"verb_lemma": "turn", "particle": "down", "max_gap": 4, "tier": "phrasal_verb", "canonical": "turn down", "idiom_ratio": 0.7},
            ],
            "slot_templates": [
                {"pattern": ["make", "POSS", "mind"], "tier": "idiomatic", "canonical": "make one's mind", "idiom_ratio": 0.8},
            ],
            "reflexive_frames": [],
            "flex_frames": [],
        }
        lem_en = {"turned": ["turn"], "made": ["make"]}
        lex_de = {
            "contiguous": [],
            "separable_frames": [],
            "slot_templates": [],
            "reflexive_frames": [],
            "flex_frames": [{"tokens": ["ahnung", "haben"], "max_gap": 4, "tier": "idiomatic", "canonical": "Ahnung haben", "idiom_ratio": 0.8}],
        }
        slices = {
            "en": compile_language_slice("en", lex_en, lem_en, {"by the way"}, {"in fact"}, FLEX_REVERSIBLE_LANGS),
            "de": compile_language_slice("de", lex_de, {"habe": ["haben"]}, set(), set(), FLEX_REVERSIBLE_LANGS),
        }
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "mwe_stage1.bin"
            info = write_mwe1_bundle(out, slices)
            self.assertEqual(info["langCount"], 2)
            verify_mwe1_bytes(out.read_bytes())

            reader = Mwe1Reader(out)
            en_m = BinaryStage1Matcher("en", reader.slice_for("en"))
            hits = en_m.match_tokens(tokenize_surface("By the way, in fact, she turned the offer down."))
            by_can = {h["canonical"]: h for h in hits}
            self.assertTrue(by_can["by the way"]["is_fast_path"])
            self.assertTrue(by_can["in fact"]["is_blocked"])
            self.assertTrue(by_can["turn down"]["is_disc"])
            self.assertFalse(by_can["turn down"]["is_basic_motion"])

            de_m = BinaryStage1Matcher("de", reader.slice_for("de"))
            dh = de_m.match_tokens(tokenize_surface("Ich habe keine Ahnung."))
            self.assertEqual(len(dh), 1)
            self.assertEqual(dh[0]["canonical"], "Ahnung haben")
            self.assertFalse(dh[0]["is_basic_motion"])

    def test_romance_apostrophe_does_not_strip_external_preposition(self) -> None:
        lex_it = {
            "contiguous": [{"tokens": ["andare", "avanti"], "tier": "other_phrase", "canonical": "andare avanti", "idiom_ratio": 0.0}],
            "separable_frames": [], "slot_templates": [], "reflexive_frames": [], "flex_frames": [],
        }
        sl = compile_language_slice("it", lex_it, {}, set(), set(), FLEX_REVERSIBLE_LANGS)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "it.bin"
            write_mwe1_bundle(out, {"it": sl})
            it_m = BinaryStage1Matcher("it", Mwe1Reader(out).slice_for("it"))
            self.assertEqual(it_m.match_tokens(tokenize_surface("cerca d'andare avanti")), [])
            hits = it_m.match_tokens(tokenize_surface("prova andare avanti"))
            self.assertEqual(len(hits), 1)

    def test_decoder_rejects_weak_bridge_edge(self) -> None:
        tok_probs = [0.9, 0.9, 0.9, 0.9]
        pair_probs = [
            [0.0, 0.9, 0.05, 0.05],
            [0.9, 0.0, 0.65, 0.05],
            [0.05, 0.65, 0.0, 0.9],
            [0.05, 0.05, 0.9, 0.0],
        ]
        self.assertEqual(verify_mod.decode_fixed_phrases(tok_probs, pair_probs, [1, 2, 3, 4], 0.5, 0.5), [[1, 2], [3, 4]])


if __name__ == "__main__":
    unittest.main()
