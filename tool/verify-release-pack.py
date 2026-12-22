#!/usr/bin/env python3
"""Verify a v3+ UnifiedMweV4 LiteRT + MWE1 binary release pack without PyTorch."""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "train"))
from stage1_binary import Mwe1Reader, TIER_ONEHOT_BY_CODE, TIER_TO_CODE, verify_mwe1_bytes  # noqa: E402
from stage1_matcher import BinaryStage1Matcher, CLAUSE_BREAK_CHARS  # noqa: E402

REQUIRED_FILES = (
    "mwe_v4_L0_L4_emb4bb8.tflite",
    "mwe_v4_L4_L12_int8.tflite",
    "mwe_stage1.bin",
    "mwe_bpe.bin",
    "thresholds.json",
)
ALL_12 = ("en", "es", "ca", "fr", "de", "it", "pt", "nl", "pl", "sv", "ru", "uk")
SEQ_LEN = 64
MAX_WORDS = 48
MAX_CANDS = 16
STRUCT_FEAT_DIM = 15
MBPE_MAGIC = b"MBPE"
MBPE_HEADER_BYTES = 20


def sigmoid(x):
    import numpy as np
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def verify_mbpe_binary(path: Path) -> dict[str, int]:
    raw = path.read_bytes()
    if len(raw) < MBPE_HEADER_BYTES or raw[:4] != MBPE_MAGIC:
        raise ValueError(f"Invalid MBPE file: {path}")
    version, vocab_count, merge_count, pool_bytes = struct.unpack_from("<IIII", raw, 4)
    if version != 1 or vocab_count <= 0 or merge_count < 0 or pool_bytes < 0:
        raise ValueError(f"Invalid MBPE header: v={version} vocab={vocab_count} merges={merge_count}")
    offsets_start = MBPE_HEADER_BYTES + pool_bytes
    merges_start = offsets_start + (vocab_count + 1) * 4
    expected_size = merges_start + merge_count * 12
    if len(raw) < expected_size:
        raise ValueError(f"Truncated MBPE payload: {len(raw)} < {expected_size}")
    prev = struct.unpack_from("<I", raw, offsets_start)[0]
    if prev > pool_bytes:
        raise ValueError(f"Invalid MBPE initial offset: {prev}")
    for tid in range(vocab_count):
        nxt = struct.unpack_from("<I", raw, offsets_start + (tid + 1) * 4)[0]
        if nxt < prev or nxt > pool_bytes:
            raise ValueError(f"Invalid MBPE offset at {tid}: {prev}..{nxt}")
        prev = nxt
    return {"bytes": len(raw), "vocabCount": vocab_count, "mergeCount": merge_count}


def decode_fixed_phrases(
    tok_probs: list[float],
    pair_probs: list[list[float]],
    token_ids: list[int],
    tok_thresh: float = 0.5,
    pair_thresh: float = 0.5,
    max_len: int = 8,
) -> list[list[int]]:
    n = len(tok_probs)
    if n < 2:
        return []
    soft_thresh = tok_thresh * 0.8
    edges = []
    for i in range(n):
        if tok_probs[i] < soft_thresh:
            continue
        for j in range(i + 1, n):
            if tok_probs[j] < soft_thresh:
                continue
            if tok_probs[i] < tok_thresh and tok_probs[j] < tok_thresh:
                continue
            p_ij = pair_probs[i][j]
            if p_ij >= pair_thresh:
                edges.append((p_ij, i, j))
    if not edges:
        return []
    edges.sort(key=lambda x: x[0], reverse=True)
    parent = list(range(n))
    members = {idx: [idx] for idx in range(n)}
    min_cross = pair_thresh * 0.70

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for _, i, j in edges:
        ri, rj = find(i), find(j)
        if ri == rj:
            continue
        ga, gb = members[ri], members[rj]
        if len(ga) + len(gb) > max_len:
            continue
        cross = [pair_probs[a][b] if a < b else pair_probs[b][a] for a in ga for b in gb]
        if min(cross) < min_cross or (sum(cross) / len(cross)) < pair_thresh:
            continue
        parent[rj] = ri
        ga.extend(gb)
        del members[rj]
    return sorted(sorted(token_ids[idx] for idx in grp) for grp in members.values() if len(grp) >= 2)


def compute_span_geom(tokens: list[dict], cand_tids: list[int]) -> tuple[bool, bool, int]:
    st = sorted(cand_tids)
    pos_by_id = {int(t["id"]): idx for idx, t in enumerate(tokens)}
    wpos = {}
    wi = 0
    for t in tokens:
        if not t["isPunct"]:
            wpos[int(t["id"])] = wi
            wi += 1
    is_disc = st != list(range(st[0], st[0] + len(st)))
    wp = [wpos[x] for x in st if x in wpos]
    gap = sum(max(0, b - a - 1) for a, b in zip(wp, wp[1:]))
    if gap > 0:
        is_disc = True
    li = pos_by_id.get(st[-1], len(tokens) - 1)
    if li >= len(tokens) - 1:
        is_cf = True
    else:
        nxt = tokens[li + 1]
        is_cf = bool(nxt["isPunct"]) and any(ch in CLAUSE_BREAK_CHARS for ch in str(nxt["form"]))
    return is_disc, is_cf, gap


def build_struct_feats(tier: str, is_disc: bool, is_cf: bool, gap: int, span_len: int, ratio: float, is_bm: bool, is_sr: bool, is_cont: bool) -> list[float]:
    feats = [
        1.0 if is_disc else 0.0,
        1.0 if is_cf else 0.0,
        min(max(gap, 0), 10) / 10.0,
        min(max(span_len, 0), 6) / 6.0,
        min(max(float(ratio), 0.0), 1.0),
        1.0 if is_bm else 0.0,
        1.0 if is_sr else 0.0,
    ]
    onehot = [0.0] * 7
    onehot[TIER_ONEHOT_BY_CODE[TIER_TO_CODE.get(tier, 5)]] = 1.0
    feats.extend(onehot)
    feats.append(1.0 if is_cont else 0.0)
    return feats


def dedup_by_score(cands: list[dict]) -> list[dict]:
    ordered = sorted(cands, key=lambda c: (float(c["score"]), len(c["token_ids"])), reverse=True)
    kept, used = [], set()
    for c in ordered:
        ts = set(c["token_ids"])
        if ts & used:
            continue
        kept.append(c)
        used |= ts
    return kept


def map_inputs(interp) -> list[int]:
    in_d = interp.get_input_details()
    by_arg = {}
    for d in in_d:
        for i in range(10):
            if f"args_{i}" in d["name"]:
                by_arg[i] = d["index"]
                break
    return [by_arg[i] for i in range(len(in_d))]


def map_outputs(interp) -> dict[str, int]:
    out = {}
    for d in interp.get_output_details():
        sh = tuple(int(v) for v in d["shape"])
        if sh == (1, SEQ_LEN, 384):
            out["h4"] = d["index"]
        elif sh == (1, MAX_WORDS, 2):
            out["tok"] = d["index"]
        elif sh == (1, MAX_WORDS, MAX_WORDS):
            out["pair"] = d["index"]
        elif sh == (1, MAX_CANDS):
            out["cand"] = d["index"]
    return out


def encode_tensors(row: dict, s1_hits: list[dict]) -> tuple[list, list[dict]]:
    import numpy as np
    toks = [{"id": int(tid), "form": str(w), "isPunct": bool(p)} for tid, w, p in zip(row["token_ids"], row["words"], row["is_punct"])][:MAX_WORDS]
    tids = [int(t["id"]) for t in toks]
    tid_to_wi = {tid: wi for wi, tid in enumerate(tids)}
    n_words = len(toks)

    wpm = np.zeros((1, MAX_WORDS, SEQ_LEN), dtype=np.float32)
    word_valid = np.zeros((1, MAX_WORDS), dtype=np.float32)
    for wi, sp in enumerate(row["word_spans"][:MAX_WORDS]):
        s0, s1 = int(sp[0]), int(sp[1])
        if s1 > s0:
            wpm[0, wi, s0:s1] = 1.0 / (s1 - s0)
            word_valid[0, wi] = 1.0

    cand_mean = np.zeros((1, MAX_CANDS, MAX_WORDS), dtype=np.float32)
    cand_start = np.zeros((1, MAX_CANDS, MAX_WORDS), dtype=np.float32)
    cand_end = np.zeros((1, MAX_CANDS, MAX_WORDS), dtype=np.float32)
    cand_ctx = np.zeros((1, MAX_CANDS, MAX_WORDS), dtype=np.float32)
    cand_bin = np.zeros((1, MAX_CANDS, MAX_WORDS), dtype=np.float32)
    cand_struct = np.zeros((1, MAX_CANDS, STRUCT_FEAT_DIM), dtype=np.float32)

    tid_set = set(tids)
    raw_sets = [set(int(x) for x in h["token_ids"] if int(x) in tid_set) for h in s1_hits]
    vh = []
    for h, hs in zip(s1_hits, raw_sets):
        if len(vh) >= MAX_CANDS:
            break
        wis = sorted({tid_to_wi[x] for x in hs if x in tid_to_wi and word_valid[0, tid_to_wi[x]] > 0})
        if len(wis) < 2:
            continue
        ci = len(vh)
        inv = 1.0 / len(wis)
        for wi in wis:
            cand_mean[0, ci, wi] = inv
            cand_bin[0, ci, wi] = 1.0
        cand_start[0, ci, wis[0]] = 1.0
        cand_end[0, ci, wis[-1]] = 1.0
        ctx_wis = [wi for wi in range(n_words) if word_valid[0, wi] > 0 and wi not in set(wis)]
        if ctx_wis:
            cinv = 1.0 / len(ctx_wis)
            for wi in ctx_wis:
                cand_ctx[0, ci, wi] = cinv
        sp = sorted(hs)
        id_, icf, gp = compute_span_geom(toks, sp)
        is_cont = any(hs < other for other in raw_sets)
        cand_struct[0, ci] = np.asarray(
            build_struct_feats(str(h["tier"]), id_, icf, gp, len(wis), float(h["idiom_ratio"]), bool(h["is_basic_motion"]), bool(h["is_slot_or_refl"]), is_cont),
            dtype=np.float32,
        )
        vh.append({**h, "token_ids": sp, "_wis": wis})

    ids_arr = np.asarray([row["input_ids"]], dtype=np.int32)
    attn_arr = np.asarray([row["attention_mask"]], dtype=np.int32)
    return [ids_arr, attn_arr, wpm, word_valid, cand_mean, cand_start, cand_end, cand_ctx, cand_bin, cand_struct], vh


def main() -> int:
    import numpy as np
    from ai_edge_litert.interpreter import Interpreter

    parser = argparse.ArgumentParser(description="Verify a UnifiedMweV4 LiteRT + MWE1 release pack")
    parser.add_argument("--assets-dir", required=True, type=Path)
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--max-archive-mb", type=float, default=55.0)
    parser.add_argument("--check-thresholds", type=Path)
    parser.add_argument("--strict-parity", action="store_true")
    parser.add_argument("--max-mismatches", type=int, default=0)
    parser.add_argument("--write-metrics", type=Path)
    args = parser.parse_args()

    for name in REQUIRED_FILES:
        p = args.assets_dir / name
        if not p.is_file() or p.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty asset: {p}")

    archive_mb = None
    if args.archive is not None:
        archive_mb = args.archive.stat().st_size / (1024 * 1024)
        if archive_mb > args.max_archive_mb:
            raise ValueError(f"Archive {archive_mb:.2f} MB exceeds {args.max_archive_mb:.2f} MB")

    thresh = json.loads((args.assets_dir / "thresholds.json").read_text(encoding="utf-8"))
    if thresh.get("schema_version") != 4:
        raise ValueError(f"Expected schema_version 4, got {thresh.get('schema_version')}")
    missing_langs = [l for l in ALL_12 if l not in thresh.get("per_lang", {})]
    if missing_langs:
        raise ValueError(f"Missing languages in thresholds.json: {missing_langs}")
    if args.check_thresholds is not None:
        expected = json.loads(args.check_thresholds.read_text(encoding="utf-8"))
        if thresh != expected:
            raise ValueError(f"Pack thresholds.json differs from {args.check_thresholds}")

    mbpe_info = verify_mbpe_binary(args.assets_dir / "mwe_bpe.bin")
    stage1_path = args.assets_dir / "mwe_stage1.bin"
    stage1_info = verify_mwe1_bytes(stage1_path.read_bytes())
    reader = Mwe1Reader(stage1_path)
    matchers = {lang: BinaryStage1Matcher(lang, reader.slice_for(lang)) for lang in ALL_12}

    lo = Interpreter(model_path=str(args.assets_dir / "mwe_v4_L0_L4_emb4bb8.tflite"))
    hi = Interpreter(model_path=str(args.assets_dir / "mwe_v4_L4_L12_int8.tflite"))
    lo.allocate_tensors()
    hi.allocate_tensors()
    lo_in, lo_out = map_inputs(lo), map_outputs(lo)
    hi_in, hi_out = map_inputs(hi), map_outputs(hi)

    tau = float(thresh["early_exit_tau"])
    ov_max = float(thresh["early_exit_ov_max"])
    rows = json.loads(args.fixture.read_text(encoding="utf-8"))
    s1_matches = 0
    phrase_matches = 0
    exited = 0
    lats = []
    mismatches = []

    for row in rows:
        lang = row["lang"]
        cfg = thresh["per_lang"][lang]
        toks = [{"id": int(tid), "form": str(w), "isPunct": bool(p)} for tid, w, p in zip(row["token_ids"], row["words"], row["is_punct"])][:MAX_WORDS]
        s1_hits = [h for h in matchers[lang].match_tokens(toks) if len(h["token_ids"]) >= 2]
        got_s1 = sorted(sorted(h["token_ids"]) for h in s1_hits)
        exp_s1 = sorted(sorted(int(x) for x in sp) for sp in row["stage1_spans"])
        if got_s1 == exp_s1:
            s1_matches += 1
        else:
            mismatches.append({"kind": "stage1", "lang": lang, "expected": exp_s1, "actual": got_s1, "text": row["text"]})

        tens, vh = encode_tensors(row, s1_hits)
        if not vh and not cfg["use_ov"]:
            got_phrases: list[list[int]] = []
            exited += 1
            lats.append(0.0)
        else:
            t0 = time.perf_counter()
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
            kept = [int(x) for x in row["kept_token_ids"]]
            non_s1 = [float(sigmoid(t4[0, wi, 0])) for wi in range(len(kept)) if wi not in s1_w]
            do_exit = all(abs(float(c4[0, i])) >= tau for i in range(len(vh))) and (
                (not cfg["use_ov"]) or ((max(non_s1) if non_s1 else 0.0) < ov_max)
            )
            if do_exit:
                exited += 1
                tok_use, pair_use, cand_use = t4, p4, c4
            else:
                for idx, arr in zip(hi_in, [h4] + tens[1:]):
                    hi.set_tensor(idx, arr)
                hi.invoke()
                tok_use = np.asarray(hi.get_tensor(hi_out["tok"]))
                pair_use = np.asarray(hi.get_tensor(hi_out["pair"]))
                cand_use = np.asarray(hi.get_tensor(hi_out["cand"]))
            lats.append((time.perf_counter() - t0) * 1000.0)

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
                tp = sigmoid(tok_use[0, :n, 0]).tolist()
                pp = sigmoid(pair_use[0, :n, :n]).tolist()
                for sp in decode_fixed_phrases(tp, pp, kept, 0.5, 0.5):
                    tup = tuple(sp)
                    if tup in s1_keys:
                        continue
                    wis = [kept.index(x) for x in sp if x in kept]
                    sc = float(np.mean([tok_use[0, w, 0] for w in wis])) if wis else 0.0
                    if sc >= float(cfg["ov_th"]):
                        pool.append({"token_ids": sp, "score": sc})
            got_phrases = sorted(sorted(c["token_ids"]) for c in dedup_by_score(pool))

        exp_phrases = sorted(sorted(int(x) for x in sp) for sp in row["phrases"])
        if got_phrases == exp_phrases:
            phrase_matches += 1
        else:
            mismatches.append({"kind": "phrases", "lang": lang, "expected": exp_phrases, "actual": got_phrases, "text": row["text"]})

    ls = sorted(lats)
    p50 = ls[len(ls) // 2] if ls else 0.0
    p95 = ls[min(len(ls) - 1, math.ceil(0.95 * len(ls)) - 1)] if ls else 0.0
    metrics = {
        "totalRows": len(rows),
        "stage1Matches": s1_matches,
        "phraseMatches": phrase_matches,
        "mismatchCount": len(mismatches),
        "earlyExitPct": round(exited / max(1, len(rows)) * 100.0, 1),
        "archiveMb": round(archive_mb, 2) if archive_mb is not None else None,
        "loModelMb": round((args.assets_dir / "mwe_v4_L0_L4_emb4bb8.tflite").stat().st_size / (1024 * 1024), 2),
        "hiModelMb": round((args.assets_dir / "mwe_v4_L4_L12_int8.tflite").stat().st_size / (1024 * 1024), 2),
        "stage1Mb": round(stage1_path.stat().st_size / (1024 * 1024), 2),
        "stage1Langs": stage1_info["langCount"],
        "mbpe": mbpe_info,
        "sentenceP50Ms": round(p50, 2),
        "sentenceP95Ms": round(p95, 2),
        "mismatches": mismatches,
    }
    print(json.dumps(metrics, indent=2))
    if args.write_metrics is not None:
        args.write_metrics.parent.mkdir(parents=True, exist_ok=True)
        args.write_metrics.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    if args.strict_parity and len(mismatches) > args.max_mismatches:
        print(f"FAIL: {len(mismatches)} mismatches (max allowed: {args.max_mismatches})", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
