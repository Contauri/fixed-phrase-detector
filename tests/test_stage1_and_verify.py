#!/usr/bin/env python3
"""Unit tests for MWE1 v1, EMB4 v1 (core+delta), MBPE v3, compat_id, Stage 1 morphosyntax, thresholds, and decoder."""

from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "train"))
sys.path.insert(0, str(REPO_ROOT / "tool"))

from emb4_binary import Emb4Reader, compile_emb4_bytes, verify_emb4_bytes  # noqa: E402
from mbpe_tokenizer import StandaloneMbpeTokenizer  # noqa: E402
from mbpe_v3 import compile_mbpe_v3_bytes, verify_mbpe_v3_bytes  # noqa: E402
from stage1_binary import Mwe1Reader, compile_language_slice, verify_mwe1_bytes, write_mwe1_bundle  # noqa: E402
from stage1_matcher import BinaryStage1Matcher, FLEX_REVERSIBLE_LANGS, clause_slice_for, norm_word, split_semicolon_clauses, tokenize_surface  # noqa: E402

verify_mod = __import__("verify-release-pack")


class TestStage1Emb4MbpeAndConfig(unittest.TestCase):
    def test_thresholds_schema_covers_all_12_languages(self) -> None:
        thresh = json.loads((REPO_ROOT / "config" / "thresholds.json").read_text(encoding="utf-8"))
        self.assertEqual(thresh["schema_version"], 7)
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

    def test_emb4_core_and_delta_fallback_and_corruption_refusal(self) -> None:
        core_ids = [0, 3, 10]
        core_rows = [
            [0.0] * 32,
            [0.25 * ((i % 4) - 1.5) for i in range(32)],
            [1.0 if i % 2 == 0 else -1.0 for i in range(32)],
        ]
        delta_ids = [3, 42]
        delta_rows = [
            core_rows[1],
            [0.5 if i % 2 == 0 else -0.5 for i in range(32)],
        ]
        core_raw = compile_emb4_bytes(core_ids, core_rows, unk_token_id=3, block_size=32)
        delta_raw = compile_emb4_bytes(delta_ids, delta_rows, unk_token_id=3, block_size=32)
        verify_emb4_bytes(core_raw)
        verify_emb4_bytes(delta_raw)

        core = Emb4Reader(core_raw)
        delta = Emb4Reader(delta_raw)
        self.assertEqual(delta.row_for_token_or_none(42), 1)
        self.assertIsNone(delta.row_for_token_or_none(10))
        self.assertEqual(
            delta.dequantize_token_with_fallback_list(10, core),
            core.dequantize_token_list(10),
        )
        self.assertEqual(
            delta.dequantize_token_with_fallback_list(999999, core),
            core.dequantize_token_list(3),
        )
        with self.assertRaises(ValueError):
            verify_emb4_bytes(b"X" + core_raw[1:])
        with self.assertRaises(ValueError):
            verify_emb4_bytes(core_raw[:-1])

    def test_mbpe_v3_slims_vocab_packs_merges_and_rejects_corruption(self) -> None:
        # Include one multi-char token ("ab") that must be stripped, keeping single-codepoint and <0x0A>.
        vocab = [b"a", b"b", b"c", b"ab", b"bc", b"<0x0A>"]
        pool = b"".join(vocab)
        offsets = [0]
        for v in vocab:
            offsets.append(offsets[-1] + len(v))
        merges = struct.pack("<III", 1, 2, 4) + struct.pack("<III", 0, 1, 3)
        v1 = struct.pack("<4sIIII", b"MBPE", 1, len(vocab), 2, len(pool)) + pool + struct.pack(f"<{len(offsets)}I", *offsets) + merges
        v3 = compile_mbpe_v3_bytes(v1)
        info = verify_mbpe_v3_bytes(v3)
        self.assertEqual(info["version"], 3)
        self.assertEqual(info["vocabCount"], 6)
        self.assertEqual(info["entryCount"], 4)  # a, b, c, <0x0A>
        self.assertEqual(info["mergeCount"], 2)
        merges_off = struct.unpack_from("<I", v3, 24)[0]
        # Binary search order must place (0, 1) -> (rank=1, 3) before (1, 2) -> (rank=0, 4).
        k0 = int.from_bytes(v3[merges_off : merges_off + 5], "little")
        k1 = int.from_bytes(v3[merges_off + 5 : merges_off + 10], "little")
        v0 = int.from_bytes(v3[merges_off + 10 : merges_off + 15], "little")
        v1_m = int.from_bytes(v3[merges_off + 15 : merges_off + 20], "little")
        self.assertEqual((k0 >> 18, k0 & 0x3FFFF, v0 >> 18, v0 & 0x3FFFF), (0, 1, 1, 3))
        self.assertEqual((k1 >> 18, k1 & 0x3FFFF, v1_m >> 18, v1_m & 0x3FFFF), (1, 2, 0, 4))
        with self.assertRaises(ValueError):
            verify_mbpe_v3_bytes(v3[:-1])
        with self.assertRaises(ValueError):
            verify_mbpe_v3_bytes(struct.pack("<4sI", b"MBPE", 2) + v3[8:])

    def test_compat_id_hashes_all_base_artifacts_and_dims(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            names = (
                "mwe_v4_L0_L4_noemb_int8.tflite",
                "mwe_v4_L4_L12_int8.tflite",
                "emb_core.bin",
                "mwe_bpe.bin",
            )
            for name in names:
                (d / name).write_bytes(name.encode("utf-8"))
            cfg = {"hidden_size": 384, "max_cands": 16, "max_words": 48, "seq_len": 64, "struct_feat_dim": 15}
            base_id = verify_mod.compute_compat_id(d, cfg)
            # Mutating any model/vocab artifact or config dimension must change compat_id.
            (d / "mwe_v4_L4_L12_int8.tflite").write_bytes(b"changed-hi")
            self.assertNotEqual(base_id, verify_mod.compute_compat_id(d, cfg))
            (d / "mwe_v4_L4_L12_int8.tflite").write_bytes(b"mwe_v4_L4_L12_int8.tflite")
            (d / "mwe_bpe.bin").write_bytes(b"changed-bpe")
            self.assertNotEqual(base_id, verify_mod.compute_compat_id(d, cfg))
            (d / "mwe_bpe.bin").write_bytes(b"mwe_bpe.bin")
            self.assertNotEqual(base_id, verify_mod.compute_compat_id(d, {**cfg, "seq_len": 128}))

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

    def test_nfd_surface_tokenization_and_turkish_norm_word(self) -> None:
        import unicodedata

        pl_nfd = "W kaz\u0307dym razie moz\u0307e juz\u0307 przyszedl, zdaje sie\u0328, z\u0307e ma racje\u0328."
        pl_nfc = unicodedata.normalize("NFC", pl_nfd)
        self.assertEqual(len(tokenize_surface(pl_nfd)), len(tokenize_surface(pl_nfc)))
        self.assertTrue(all(not t["isPunct"] for t in tokenize_surface("Despue\u0301s")))
        self.assertEqual(norm_word("İstanbul"), "istanbul")

    def test_mbpe_tokenizer_nfc_normalizes_words(self) -> None:
        import unicodedata

        # Build minimal MBPE v3 containing single codepoints for NFC "é" and combining acute.
        vocab = [b"<pad>", b"</s>", b"<s>", b"<unk>", "▁".encode(), b"e", "\u0301".encode(), "é".encode()]
        pool = b"".join(vocab)
        offsets = [0]
        for v in vocab:
            offsets.append(offsets[-1] + len(v))
        v1 = struct.pack("<4sIIII", b"MBPE", 1, len(vocab), 0, len(pool)) + pool + struct.pack(f"<{len(offsets)}I", *offsets)
        v3 = compile_mbpe_v3_bytes(v1)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "mwe_bpe.bin"
            p.write_bytes(v3)
            tok = StandaloneMbpeTokenizer(p)
            nfd_ids, _, _, _ = tok.encode_words(["e\u0301"], [1])
            nfc_ids, _, _, _ = tok.encode_words([unicodedata.normalize("NFC", "e\u0301")], [1])
            self.assertEqual(nfd_ids, nfc_ids)

    def test_encode_tensors_excludes_blocked_and_preserves_fast_path_past_max_cands(self) -> None:
        words = [f"w{i}" for i in range(40)]
        tids = list(range(1, 41))
        row = {
            "words": words,
            "token_ids": tids,
            "is_punct": [False] * 40,
            "input_ids": [2] + list(range(10, 50)) + [1] + [0] * 22,
            "attention_mask": [1] * 42 + [0] * 22,
            "word_spans": [[i + 1, i + 2] for i in range(40)],
        }
        s1_hits = [
            {"token_ids": [1, 2], "tier": "functional", "idiom_ratio": 0.1, "is_basic_motion": False, "is_slot_or_refl": False, "is_blocked": True, "is_fast_path": False},
        ]
        for i in range(18):
            s1_hits.append({
                "token_ids": [i + 3, i + 4], "tier": "other_phrase", "idiom_ratio": 0.5,
                "is_basic_motion": False, "is_slot_or_refl": False, "is_blocked": False, "is_fast_path": False,
            })
        s1_hits.append({
            "token_ids": [35, 36], "tier": "idiomatic", "idiom_ratio": 0.9,
            "is_basic_motion": False, "is_slot_or_refl": False, "is_blocked": False, "is_fast_path": True,
        })
        _tens, vh, fp_hits = verify_mod.encode_tensors(row, s1_hits)
        self.assertEqual(len(vh), verify_mod.MAX_CANDS)
        self.assertTrue(all(not h["is_blocked"] and not h["is_fast_path"] for h in vh))
        self.assertEqual([h["token_ids"] for h in fp_hits], [[35, 36]])

    def test_verify_mbpe_v3_rejects_bad_utf8_and_duplicate_entry_ids(self) -> None:
        # Bad UTF-8 single-byte token 0xFF
        hdr = struct.pack("<4sIIIIII", b"MBPE", 3, 4, 1, 0, 1, 40)
        bad_utf8 = hdr + b"\xff" + b"\x00\x00\x00" + struct.pack("<III", 1, 0, 1)
        with self.assertRaises(ValueError):
            verify_mbpe_v3_bytes(bad_utf8)
        # Duplicate entry token id (id 1 twice)
        hdr2 = struct.pack("<4sIIIIII", b"MBPE", 3, 4, 2, 0, 2, 48)
        dup_ids = hdr2 + b"ab" + b"\x00\x00" + struct.pack("<IIIII", 1, 1, 0, 1, 2)
        with self.assertRaises(ValueError):
            verify_mbpe_v3_bytes(dup_ids)
        # Multi-codepoint entry "ab"
        hdr3 = struct.pack("<4sIIIIII", b"MBPE", 3, 4, 1, 0, 2, 44)
        multi_cp = hdr3 + b"ab" + b"\x00\x00" + struct.pack("<III", 1, 0, 2)
        with self.assertRaises(ValueError):
            verify_mbpe_v3_bytes(multi_cp)
        # 5-byte non-byte-token entry "abcde"
        hdr4 = struct.pack("<4sIIIIII", b"MBPE", 3, 4, 1, 0, 5, 48)
        five_b = hdr4 + b"abcde" + b"\x00\x00\x00" + struct.pack("<III", 1, 0, 5)
        with self.assertRaises(ValueError):
            verify_mbpe_v3_bytes(five_b)
        # Malformed hex byte token "<0xZZ>"
        hdr5 = struct.pack("<4sIIIIII", b"MBPE", 3, 4, 1, 0, 6, 48)
        bad_hex = hdr5 + b"<0xZZ>" + b"\x00\x00" + struct.pack("<III", 1, 0, 6)
        with self.assertRaises(ValueError):
            verify_mbpe_v3_bytes(bad_hex)
        # Non-zero initial offset
        hdr6 = struct.pack("<4sIIIIII", b"MBPE", 3, 4, 1, 0, 2, 44)
        nonzero_init = hdr6 + b"ab" + b"\x00\x00" + struct.pack("<III", 1, 1, 2)
        with self.assertRaises(ValueError):
            verify_mbpe_v3_bytes(nonzero_init)
        # Merge rank >= merge_count (rank=2 with merge_count=2)
        hdr7 = struct.pack("<4sIIIIII", b"MBPE", 3, 8, 2, 2, 2, 52)
        key0 = ((1 << 18) | 2).to_bytes(5, "little")
        key1 = ((2 << 18) | 3).to_bytes(5, "little")
        val0 = ((0 << 18) | 4).to_bytes(5, "little")
        val1 = ((2 << 18) | 5).to_bytes(5, "little")
        bad_rank = hdr7 + b"ab\x00\x00" + struct.pack("<IIIII", 1, 2, 0, 1, 2) + key0 + key1 + val0 + val1
        with self.assertRaises(ValueError):
            verify_mbpe_v3_bytes(bad_rank)

    def test_classify_phrase_mismatch_closes_row_and_neighbor_bypasses(self) -> None:
        import numpy as np

        cfg_no_ov = {"s1_th": 1.5, "ov_th": 3.0, "use_ov": False}
        cfg_ov = {"s1_th": 1.5, "ov_th": 3.0, "use_ov": True}
        kept = [1, 2, 3, 4, 5]
        tok_zero = np.full((1, 5, 2), -5.0, dtype=np.float32)
        pair_zero = np.full((1, 5, 5), -5.0, dtype=np.float32)

        # Genuine borderline Stage 1 margin passes
        v1 = verify_mod.classify_phrase_mismatch(
            got_phrases=[[1, 2]], exp_phrases=[], cand_logit_by_span={(1, 2): 1.65},
            s1_keys={(1, 2)}, kept=kept, tok_use=tok_zero, pair_use=pair_zero,
            cfg=cfg_no_ov, borderline_margin=0.35,
        )
        self.assertTrue(v1["borderline"])
        self.assertEqual(v1["reason"], "threshold_margin")

        # Non-borderline Stage 1 mismatch fails even if alt_phrases differs from expected
        v2 = verify_mod.classify_phrase_mismatch(
            got_phrases=[[1, 2]], exp_phrases=[], cand_logit_by_span={(1, 2): 3.2},
            s1_keys={(1, 2)}, kept=kept, tok_use=tok_zero, pair_use=pair_zero,
            cfg=cfg_no_ov, borderline_margin=0.35, alt_phrases=[[3, 4]],
        )
        self.assertFalse(v2["borderline"])

        # Exact alternate-branch match verifies genuine L4/L12 early-exit flip
        v3 = verify_mod.classify_phrase_mismatch(
            got_phrases=[[1, 2]], exp_phrases=[[3, 4]], cand_logit_by_span={(1, 2): 3.2},
            s1_keys={(1, 2)}, kept=kept, tok_use=tok_zero, pair_use=pair_zero,
            cfg=cfg_no_ov, borderline_margin=0.35, alt_phrases=[[3, 4]],
        )
        self.assertTrue(v3["borderline"])
        self.assertEqual(v3["reason"], "l4_exit_flip")

        # Dropped fast_path span is never borderline
        v4 = verify_mod.classify_phrase_mismatch(
            got_phrases=[], exp_phrases=[[1, 2]], cand_logit_by_span={},
            s1_keys={(1, 2)}, kept=kept, tok_use=tok_zero, pair_use=pair_zero,
            cfg=cfg_no_ov, borderline_margin=0.35,
        )
        self.assertFalse(v4["borderline"])

        # Large-margin OV mismatch with unrelated adjacent token near logit 0.0 must FAIL
        tok_adj = np.full((1, 5, 2), -5.0, dtype=np.float32)
        tok_adj[0, 0, 0] = 0.01  # unrelated neighbor at token 1
        tok_adj[0, 2, 0] = 5.0
        tok_adj[0, 3, 0] = 5.0
        pair_adj = np.full((1, 5, 5), -5.0, dtype=np.float32)
        pair_adj[0, 2, 3] = 5.0
        pair_adj[0, 3, 2] = 5.0
        v5 = verify_mod.classify_phrase_mismatch(
            got_phrases=[[3, 4]], exp_phrases=[], cand_logit_by_span={},
            s1_keys=set(), kept=kept, tok_use=tok_adj, pair_use=pair_adj,
            cfg=cfg_ov, borderline_margin=0.35,
        )
        self.assertFalse(v5["borderline"])

        # Genuine OV boundary flip (neighbor at -0.15 stays above soft_thresh 0.4 at 0.0, drops at -0.35 leaving [3, 4]) passes
        tok_b = np.full((1, 5, 2), -5.0, dtype=np.float32)
        tok_b[0, 1, 0] = -0.15
        tok_b[0, 2, 0] = 3.4
        tok_b[0, 3, 0] = 3.9
        pair_b = np.full((1, 5, 5), -5.0, dtype=np.float32)
        pair_b[0, 1, 2] = pair_b[0, 2, 1] = 1.6
        pair_b[0, 1, 3] = pair_b[0, 3, 1] = 1.6
        pair_b[0, 2, 3] = pair_b[0, 3, 2] = 3.5
        self.assertEqual(verify_mod._ov_envelope_spans(tok_b, pair_b, kept, set(), 3.0, 0.0), set())
        self.assertEqual(verify_mod._ov_envelope_spans(tok_b, pair_b, kept, set(), 3.0, -0.35), {(3, 4)})
        v6 = verify_mod.classify_phrase_mismatch(
            got_phrases=[], exp_phrases=[[3, 4]], cand_logit_by_span={},
            s1_keys=set(), kept=kept, tok_use=tok_b, pair_use=pair_b,
            cfg=cfg_ov, borderline_margin=0.35,
        )
        self.assertTrue(v6["borderline"])

        # Dropped +10.0 OV span must FAIL (present in ov_0, ov_lo, and ov_hi)
        tok_strong = np.full((1, 5, 2), -5.0, dtype=np.float32)
        tok_strong[0, 2, 0] = 10.0
        tok_strong[0, 3, 0] = 10.0
        pair_strong = np.full((1, 5, 5), -5.0, dtype=np.float32)
        pair_strong[0, 2, 3] = pair_strong[0, 3, 2] = 10.0
        v7 = verify_mod.classify_phrase_mismatch(
            got_phrases=[], exp_phrases=[[3, 4]], cand_logit_by_span={},
            s1_keys=set(), kept=kept, tok_use=tok_strong, pair_use=pair_strong,
            cfg=cfg_ov, borderline_margin=0.35,
        )
        self.assertFalse(v7["borderline"])

        # Disjoint borderline Stage 1 flip plus dropped +10.0 OV span must FAIL
        v8 = verify_mod.classify_phrase_mismatch(
            got_phrases=[[1, 2]], exp_phrases=[[3, 4]], cand_logit_by_span={(1, 2): 1.65},
            s1_keys={(1, 2)}, kept=kept, tok_use=tok_strong, pair_use=pair_strong,
            cfg=cfg_ov, borderline_margin=0.35,
        )
        self.assertFalse(v8["borderline"])

        # Fabricated -5.0 OV span (not in ov_0) must FAIL
        v9 = verify_mod.classify_phrase_mismatch(
            got_phrases=[[3, 4]], exp_phrases=[], cand_logit_by_span={},
            s1_keys=set(), kept=kept, tok_use=tok_zero, pair_use=pair_zero,
            cfg=cfg_ov, borderline_margin=0.35,
        )
        self.assertFalse(v9["borderline"])

        # Extra OV span whose +0.35 envelope merges into an unexpected +5.0 partner must FAIL
        tok_merge = np.full((1, 5, 2), -5.0, dtype=np.float32)
        tok_merge[0, 1, 0] = 5.0
        tok_merge[0, 2, 0] = 3.5
        tok_merge[0, 3, 0] = 3.5
        pair_merge = np.full((1, 5, 5), -5.0, dtype=np.float32)
        pair_merge[0, 1, 2] = pair_merge[0, 2, 1] = -0.1
        pair_merge[0, 1, 3] = pair_merge[0, 3, 1] = -0.1
        pair_merge[0, 2, 3] = pair_merge[0, 3, 2] = 5.0
        self.assertIn((3, 4), verify_mod._ov_envelope_spans(tok_merge, pair_merge, kept, set(), 3.0, 0.0))
        self.assertIn((2, 3, 4), verify_mod._ov_envelope_spans(tok_merge, pair_merge, kept, set(), 3.0, 0.35))
        v10 = verify_mod.classify_phrase_mismatch(
            got_phrases=[[3, 4]], exp_phrases=[], cand_logit_by_span={},
            s1_keys=set(), kept=kept, tok_use=tok_merge, pair_use=pair_merge,
            cfg=cfg_ov, borderline_margin=0.35,
        )
        self.assertFalse(v10["borderline"])

        # Dropped fast_path span must FAIL even when a duplicate candidate has a borderline margin
        v11 = verify_mod.classify_phrase_mismatch(
            got_phrases=[], exp_phrases=[[1, 2]], cand_logit_by_span={(1, 2): 1.55},
            s1_keys={(1, 2)}, kept=kept, tok_use=tok_zero, pair_use=pair_zero,
            cfg=cfg_no_ov, borderline_margin=0.35, fast_path_keys={(1, 2)},
        )
        self.assertFalse(v11["borderline"])

    def test_cyrillic_only_acute_stripping_and_curly_apostrophes(self) -> None:
        self.assertEqual(norm_word("поча\u0301ти"), "почати")
        self.assertEqual(norm_word("приве\u0301т"), "привет")
        self.assertEqual(norm_word("cafe\u0301"), "café")
        self.assertEqual(norm_word("si\u0301"), "sí")
        self.assertEqual(norm_word("da\u0301"), "dá")
        self.assertEqual(norm_word("can\u2019t"), "can't")
        self.assertEqual(norm_word("d\u2018accord"), "d'accord")

    def test_pt_conjugated_hyphenated_and_es_gerund_enclitics(self) -> None:
        lex_pt = {
            "contiguous": [{"tokens": ["deu", "conta"], "tier": "idiomatic", "canonical": "deu conta", "idiom_ratio": 0.9}],
            "separable_frames": [], "slot_templates": [], "reflexive_frames": [], "flex_frames": [],
        }
        lex_es = {
            "contiguous": [{"tokens": ["dar", "cuenta"], "tier": "idiomatic", "canonical": "dar cuenta", "idiom_ratio": 0.9}],
            "separable_frames": [], "slot_templates": [], "reflexive_frames": [], "flex_frames": [],
        }
        sl_pt = compile_language_slice("pt", lex_pt, {}, set(), set(), FLEX_REVERSIBLE_LANGS)
        sl_es = compile_language_slice("es", lex_es, {"dando": ["dar"]}, set(), set(), FLEX_REVERSIBLE_LANGS)
        with tempfile.TemporaryDirectory() as tmp:
            p_pt = Path(tmp) / "pt.bin"
            p_es = Path(tmp) / "es.bin"
            write_mwe1_bundle(p_pt, {"pt": sl_pt})
            write_mwe1_bundle(p_es, {"es": sl_es})
            pt_m = BinaryStage1Matcher("pt", Mwe1Reader(p_pt).slice_for("pt"))
            es_m = BinaryStage1Matcher("es", Mwe1Reader(p_es).slice_for("es"))
            self.assertEqual(len(pt_m.match_tokens(tokenize_surface("Ela deu-se conta"))), 1)
            self.assertEqual(len(es_m.match_tokens(tokenize_surface("dándose cuenta"))), 1)

    def test_semicolon_clause_slice_and_split(self) -> None:
        toks = tokenize_surface("He had given up; he had lost desire; he left.")
        clauses = split_semicolon_clauses(toks)
        self.assertEqual(len(clauses), 3)
        self.assertEqual([t["form"] for t in clauses[0]], ["He", "had", "given", "up"])
        self.assertEqual([t["form"] for t in clauses[1]], ["he", "had", "lost", "desire"])
        self.assertEqual([t["form"] for t in clauses[2]], ["he", "left", "."])
        tap_idx = next(i for i, t in enumerate(toks) if t["form"] == "given")
        self.assertEqual([t["form"] for t in clause_slice_for(toks, tap_idx)], ["He", "had", "given", "up"])
        self.assertEqual(clause_slice_for(toks, -1), toks)
        self.assertEqual(clause_slice_for(toks, 999), toks)

    def test_verify_tar_archive_rejects_hidden_nested_symlink_and_mismatch(self) -> None:
        import io
        import tarfile

        expected = ("a.bin", "b.json")

        def make_tar(path: Path, entries: list[tuple[str, bytes, int]]) -> None:
            with tarfile.open(path, "w:gz") as tf:
                for name, data, mtype in entries:
                    info = tarfile.TarInfo(name=name)
                    info.type = mtype
                    if mtype == tarfile.SYMTYPE:
                        info.linkname = "a.bin"
                        tf.addfile(info)
                    else:
                        info.size = len(data)
                        tf.addfile(info, io.BytesIO(data))

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            clean = d / "clean.tar.gz"
            make_tar(clean, [("a.bin", b"1", tarfile.REGTYPE), ("b.json", b"{}", tarfile.REGTYPE)])
            verify_mod.verify_tar_archive(clean, expected)

            bad_cases = [
                ("appledouble", [("a.bin", b"1", tarfile.REGTYPE), ("b.json", b"{}", tarfile.REGTYPE), ("._a.bin", b"x", tarfile.REGTYPE)]),
                ("dsstore", [("a.bin", b"1", tarfile.REGTYPE), ("b.json", b"{}", tarfile.REGTYPE), (".DS_Store", b"x", tarfile.REGTYPE)]),
                ("nested", [("sub/a.bin", b"1", tarfile.REGTYPE), ("b.json", b"{}", tarfile.REGTYPE)]),
                ("parent", [("../a.bin", b"1", tarfile.REGTYPE), ("b.json", b"{}", tarfile.REGTYPE)]),
                ("symlink", [("a.bin", b"", tarfile.SYMTYPE), ("b.json", b"{}", tarfile.REGTYPE)]),
                ("missing", [("a.bin", b"1", tarfile.REGTYPE)]),
                ("extra", [("a.bin", b"1", tarfile.REGTYPE), ("b.json", b"{}", tarfile.REGTYPE), ("c.txt", b"x", tarfile.REGTYPE)]),
                ("duplicate", [("a.bin", b"1", tarfile.REGTYPE), ("a.bin", b"1", tarfile.REGTYPE), ("b.json", b"{}", tarfile.REGTYPE)]),
            ]
            for label, entries in bad_cases:
                p = d / f"{label}.tar.gz"
                make_tar(p, entries)
                with self.assertRaises(ValueError, msg=label):
                    verify_mod.verify_tar_archive(p, expected)

    def test_real_book_smoke_suite_schema_and_coverage(self) -> None:
        smoke_path = REPO_ROOT / "eval" / "real_book_smoke.json"
        cases = json.loads(smoke_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(cases), 18)
        ids = set()
        langs = set()
        for case in cases:
            cid = case["id"]
            self.assertNotIn(cid, ids)
            ids.add(cid)
            lang = case["lang"]
            self.assertIn(lang, verify_mod.ALL_12)
            langs.add(lang)
            self.assertTrue(str(case["text"]).strip())
            self.assertTrue(case.get("must_detect") or case.get("must_not_detect"))
            if case.get("clause_split"):
                self.assertTrue(case.get("tap_word"))
        self.assertEqual(langs, set(verify_mod.ALL_12))


if __name__ == "__main__":
    unittest.main()
