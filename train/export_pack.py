#!/usr/bin/env python3
"""Package a UnifiedMweV4 v3+ release pack (split LiteRT, MWE1 binary, MBPE binary, thresholds, 36-row parity fixture)."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
import sys
import tarfile
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "train"))
sys.path.insert(0, str(REPO_ROOT / "tool"))
from stage1_binary import Mwe1Reader  # noqa: E402
from stage1_matcher import BinaryStage1Matcher, tokenize_surface  # noqa: E402

ALL_12 = ("en", "es", "ca", "fr", "de", "it", "pt", "nl", "pl", "sv", "ru", "uk")
SEQ_LEN = 64
MAX_WORDS = 48
BOS_ID = 2
EOS_ID = 1
PAD_ID = 0
UNK_ID = 3

verify_mod = __import__("verify-release-pack")


class StandaloneMbpeTokenizer:
    """Pure Python MBPE v1 tokenizer loaded directly from mwe_bpe.bin."""

    def __init__(self, path: Path) -> None:
        raw = path.read_bytes()
        magic, version, vocab_count, merge_count, pool_bytes = struct.unpack_from("<4sIIII", raw, 0)
        assert magic == b"MBPE" and version == 1
        offsets_start = 20 + pool_bytes
        merges_start = offsets_start + (vocab_count + 1) * 4
        self.vocab: dict[str, int] = {}
        prev = struct.unpack_from("<I", raw, offsets_start)[0]
        for tid in range(vocab_count):
            nxt = struct.unpack_from("<I", raw, offsets_start + (tid + 1) * 4)[0]
            if nxt - prev <= 4 or (nxt - prev == 6 and raw[20 + prev : 20 + prev + 3] == b"<0x"):
                s = raw[20 + prev : 20 + nxt].decode("utf-8", errors="ignore")
                self.vocab[s] = tid
            prev = nxt
        self.merges: dict[tuple[int, int], tuple[int, int]] = {}
        for rank in range(merge_count):
            l_id, r_id, m_id = struct.unpack_from("<III", raw, merges_start + rank * 12)
            self.merges[(l_id, r_id)] = (rank, m_id)
        self.byte_ids = [self.vocab.get(f"<0x{b:02X}>", UNK_ID) for b in range(256)]
        self.cache: dict[str, list[int]] = {}

    def _encode_piece(self, piece: str) -> list[int]:
        cached = self.cache.get(piece)
        if cached is not None:
            return cached
        ids: list[int] = []
        for ch in piece:
            direct = self.vocab.get(ch)
            if direct is not None:
                ids.append(direct)
            else:
                for b in ch.encode("utf-8"):
                    ids.append(self.byte_ids[b])
        while len(ids) >= 2:
            best_rank = None
            best_pair = None
            best_merged = 0
            for i in range(len(ids) - 1):
                hit = self.merges.get((ids[i], ids[i + 1]))
                if hit is not None and (best_rank is None or hit[0] < best_rank):
                    best_rank, best_merged = hit
                    best_pair = (ids[i], ids[i + 1])
            if best_pair is None:
                break
            out: list[int] = []
            i = 0
            while i < len(ids):
                if i + 1 < len(ids) and ids[i] == best_pair[0] and ids[i + 1] == best_pair[1]:
                    out.append(best_merged)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        self.cache[piece] = ids
        return ids

    def encode_words(self, words: list[str], token_ids: list[int]) -> tuple[list[int], list[int], list[list[int]], list[int]]:
        import re
        input_ids = [BOS_ID]
        spans: list[list[int]] = []
        kept: list[int] = []
        limit = SEQ_LEN - 1
        for word, tid in zip(words[:MAX_WORDS], token_ids[:MAX_WORDS]):
            if len(input_ids) >= limit:
                break
            norm = word.replace(" ", "▁")
            pref = norm if norm.startswith("▁") else ("▁" + norm)
            sub_ids: list[int] = []
            for p in re.findall(r"▁[^▁]*|[^▁]+", pref):
                sub_ids.extend(self._encode_piece(p))
            if not sub_ids:
                continue
            start = len(input_ids)
            for sid in sub_ids:
                if len(input_ids) >= limit:
                    break
                input_ids.append(sid)
            end = len(input_ids)
            if end > start:
                spans.append([start, end])
                kept.append(tid)
        input_ids.append(EOS_ID)
        attn = [1] * len(input_ids) + [0] * (SEQ_LEN - len(input_ids))
        input_ids.extend([PAD_ID] * (SEQ_LEN - len(input_ids)))
        return input_ids, attn, spans, kept


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default="v3")
    parser.add_argument("--lo-model", required=True, type=Path)
    parser.add_argument("--hi-model", required=True, type=Path)
    parser.add_argument("--stage1-bin", required=True, type=Path)
    parser.add_argument("--bpe-bin", required=True, type=Path)
    parser.add_argument("--thresholds", required=True, type=Path)
    parser.add_argument("--books-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()

    assets = args.out_dir / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    mapping = [
        (args.lo_model, assets / "mwe_v4_L0_L4_emb4bb8.tflite"),
        (args.hi_model, assets / "mwe_v4_L4_L12_int8.tflite"),
        (args.stage1_bin, assets / "mwe_stage1.bin"),
        (args.bpe_bin, assets / "mwe_bpe.bin"),
        (args.thresholds, assets / "thresholds.json"),
    ]
    for src, dst in mapping:
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)

    thresh = json.loads((assets / "thresholds.json").read_text(encoding="utf-8"))
    tau = float(thresh["early_exit_tau"])
    ov_max = float(thresh["early_exit_ov_max"])
    tok = StandaloneMbpeTokenizer(assets / "mwe_bpe.bin")
    reader = Mwe1Reader(assets / "mwe_stage1.bin")
    lo = Interpreter(model_path=str(assets / "mwe_v4_L0_L4_emb4bb8.tflite"))
    hi = Interpreter(model_path=str(assets / "mwe_v4_L4_L12_int8.tflite"))
    lo.allocate_tensors()
    hi.allocate_tensors()
    lo_in, lo_out = verify_mod.map_inputs(lo), verify_mod.map_outputs(lo)
    hi_in, hi_out = verify_mod.map_inputs(hi), verify_mod.map_outputs(hi)

    fixture_rows: list[dict] = []
    for lang in ALL_12:
        cfg = thresh["per_lang"][lang]
        matcher = BinaryStage1Matcher(lang, reader.slice_for(lang))
        sents = json.loads((args.books_dir / f"{lang}.json").read_text(encoding="utf-8"))
        pick_disc = None
        pick_cont = None
        pick_empty = None
        for sr in sents:
            text = str(sr["text"]).strip()
            toks = tokenize_surface(text)
            if len(toks) < 3 or len(toks) > 40:
                continue
            words = [str(t["form"]) for t in toks]
            tids = [int(t["id"]) for t in toks]
            isp = [bool(t["isPunct"]) for t in toks]
            input_ids, attn, spans, kept = tok.encode_words(words, tids)
            if len(spans) != len(toks) or len(spans) < 3:
                continue
            s1_hits = [h for h in matcher.match_tokens(toks) if len(h["token_ids"]) >= 2]
            row_tmp = {
                "words": words, "token_ids": tids, "is_punct": isp,
                "input_ids": input_ids, "attention_mask": attn, "word_spans": spans,
            }
            tens, vh = verify_mod.encode_tensors(row_tmp, s1_hits)
            if not vh and not cfg["use_ov"]:
                phrases: list[list[int]] = []
            else:
                for idx, arr in zip(lo_in, tens):
                    lo.set_tensor(idx, arr)
                lo.invoke()
                h4 = np.asarray(lo.get_tensor(lo_out["h4"]))
                t4 = np.asarray(lo.get_tensor(lo_out["tok"]))
                p4 = np.asarray(lo.get_tensor(lo_out["pair"]))
                c4 = np.asarray(lo.get_tensor(lo_out["cand"]))
                s1_w = set()
                for h in vh:
                    s1_w.update(h["_wis"])
                non_s1 = [float(verify_mod.sigmoid(t4[0, wi, 0])) for wi in range(len(kept)) if wi not in s1_w]
                do_exit = all(abs(float(c4[0, i])) >= tau for i in range(len(vh))) and (
                    (not cfg["use_ov"]) or ((max(non_s1) if non_s1 else 0.0) < ov_max)
                )
                if do_exit:
                    tok_use, pair_use, cand_use = t4, p4, c4
                else:
                    for idx, arr in zip(hi_in, [h4] + tens[1:]):
                        hi.set_tensor(idx, arr)
                    hi.invoke()
                    tok_use = np.asarray(hi.get_tensor(hi_out["tok"]))
                    pair_use = np.asarray(hi.get_tensor(hi_out["pair"]))
                    cand_use = np.asarray(hi.get_tensor(hi_out["cand"]))
                pool = []
                s1_keys = set()
                for i, h in enumerate(vh):
                    if h["is_blocked"]:
                        continue
                    s1_keys.add(tuple(h["token_ids"]))
                    sc = 100.0 if h["is_fast_path"] else float(cand_use[0, i])
                    if h["is_fast_path"] or sc >= float(cfg["s1_th"]):
                        pool.append({"token_ids": h["token_ids"], "score": sc})
                if cfg["use_ov"]:
                    n = len(kept)
                    tp = verify_mod.sigmoid(tok_use[0, :n, 0]).tolist()
                    pp = verify_mod.sigmoid(pair_use[0, :n, :n]).tolist()
                    for sp in verify_mod.decode_fixed_phrases(tp, pp, kept, 0.5, 0.5):
                        if tuple(sp) in s1_keys:
                            continue
                        wis = [kept.index(x) for x in sp if x in kept]
                        sc = float(np.mean([tok_use[0, w, 0] for w in wis])) if wis else 0.0
                        if sc >= float(cfg["ov_th"]):
                            pool.append({"token_ids": sp, "score": sc})
                phrases = sorted(sorted(c["token_ids"]) for c in verify_mod.dedup_by_score(pool))

            rec = {
                "lang": lang, "text": text, "words": words, "token_ids": tids, "is_punct": isp,
                "kept_token_ids": kept, "input_ids": input_ids, "attention_mask": attn,
                "word_spans": spans,
                "stage1_spans": sorted(sorted(h["token_ids"]) for h in s1_hits),
                "phrases": phrases,
            }
            has_disc = any(sp[-1] - sp[0] + 1 > len(sp) for sp in phrases)
            has_cont = any(sp[-1] - sp[0] + 1 == len(sp) for sp in phrases)
            if pick_disc is None and has_disc:
                pick_disc = rec
            elif pick_cont is None and has_cont:
                pick_cont = rec
            elif pick_empty is None and not phrases:
                pick_empty = rec
            if pick_disc is not None and pick_cont is not None and pick_empty is not None:
                break

        picked = [x for x in (pick_cont, pick_disc, pick_empty) if x is not None]
        if len(picked) < 3:
            for sr in sents:
                text = str(sr["text"]).strip()
                if any(p["text"] == text for p in picked):
                    continue
                toks = tokenize_surface(text)
                if len(toks) < 3 or len(toks) > 40:
                    continue
                words = [str(t["form"]) for t in toks]
                tids = [int(t["id"]) for t in toks]
                isp = [bool(t["isPunct"]) for t in toks]
                input_ids, attn, spans, kept = tok.encode_words(words, tids)
                if len(spans) != len(toks):
                    continue
                s1_hits = [h for h in matcher.match_tokens(toks) if len(h["token_ids"]) >= 2]
                picked.append({
                    "lang": lang, "text": text, "words": words, "token_ids": tids, "is_punct": isp,
                    "kept_token_ids": kept, "input_ids": input_ids, "attention_mask": attn,
                    "word_spans": spans, "stage1_spans": sorted(sorted(h["token_ids"]) for h in s1_hits),
                    "phrases": [],
                })
                if len(picked) == 3:
                    break
        fixture_rows.extend(picked[:3])

    fixture_path = args.out_dir / "parity_fixture.json"
    fixture_path.write_text(json.dumps(fixture_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    archive_name = f"contauri-mwe-model-{args.version}.tar.gz"
    archive_path = args.out_dir / archive_name
    with tarfile.open(archive_path, "w:gz") as tf:
        for req in verify_mod.REQUIRED_FILES:
            tf.add(assets / req, arcname=req)

    # Verify strict parity directly on the packaged archive assets.
    metrics_path = args.out_dir / "metrics.json"
    sys.argv = [
        "verify-release-pack.py",
        "--assets-dir", str(assets),
        "--fixture", str(fixture_path),
        "--archive", str(archive_path),
        "--check-thresholds", str(args.thresholds),
        "--strict-parity",
        "--write-metrics", str(metrics_path),
    ]
    rc = verify_mod.main()
    if rc != 0:
        return rc

    sums = []
    for name in (archive_name, "parity_fixture.json", "metrics.json"):
        sums.append(f"{sha256_file(args.out_dir / name)}  {name}")
    (args.out_dir / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    print(f"Pack ready: {archive_path} ({archive_path.stat().st_size / (1024 * 1024):.2f} MB), fixture={len(fixture_rows)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
