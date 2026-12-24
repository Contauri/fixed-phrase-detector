#!/usr/bin/env python3
"""Verify a modular v6+ UnifiedMweV4 release pack (mwe_base with emb_core + MBPE v3 + per-lang delta EMB4/MWE1) without PyTorch."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
import tarfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "train"))
from emb4_binary import Emb4Reader, verify_emb4_bytes  # noqa: E402
from mbpe_tokenizer import StandaloneMbpeTokenizer  # noqa: E402
from mbpe_v3 import verify_mbpe_v3_bytes  # noqa: E402
from stage1_binary import Mwe1Reader, TIER_ONEHOT_BY_CODE, TIER_TO_CODE, verify_mwe1_bytes  # noqa: E402
from stage1_matcher import BinaryStage1Matcher, CLAUSE_BREAK_CHARS, clause_slice_for, tokenize_surface  # noqa: E402

BASE_REQUIRED_FILES = (
    "mwe_v4_L0_L4_noemb_int8.tflite",
    "mwe_v4_L4_L12_int8.tflite",
    "emb_core.bin",
    "mwe_bpe.bin",
    "base_config.json",
)
LANG_REQUIRED_FILES = (
    "emb.bin",
    "stage1.bin",
    "thresholds.json",
)
ALL_12 = ("en", "es", "ca", "fr", "de", "it", "pt", "nl", "pl", "sv", "ru", "uk")
SCHEMA_VERSION = 7
SEQ_LEN = 64
MAX_WORDS = 48
MAX_CANDS = 16
STRUCT_FEAT_DIM = 15
HIDDEN_SIZE = 384
COMPAT_CFG_KEYS = ("hidden_size", "max_cands", "max_words", "seq_len", "struct_feat_dim")


def compute_compat_id(base_dir: Path, base_cfg: dict) -> str:
    h = hashlib.sha256()
    for name in (
        "mwe_v4_L0_L4_noemb_int8.tflite",
        "mwe_v4_L4_L12_int8.tflite",
        "emb_core.bin",
        "mwe_bpe.bin",
    ):
        h.update((base_dir / name).read_bytes())
    canon_cfg = json.dumps(
        {k: int(base_cfg[k]) for k in COMPAT_CFG_KEYS},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    h.update(canon_cfg)
    return h.hexdigest()[:16]


def sigmoid(x):
    import numpy as np

    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def verify_mbpe_binary(path: Path) -> dict[str, int]:
    raw = path.read_bytes()
    if len(raw) < 8 or raw[:4] != b"MBPE":
        raise ValueError(f"Invalid MBPE file: {path}")
    version = struct.unpack_from("<I", raw, 4)[0]
    if version == 3:
        return verify_mbpe_v3_bytes(raw)
    raise ValueError(f"Expected MBPE v3, got version {version}: {path}")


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
        if sh == (1, SEQ_LEN, HIDDEN_SIZE):
            out["h4"] = d["index"]
        elif sh == (1, MAX_WORDS, 2):
            out["tok"] = d["index"]
        elif sh == (1, MAX_WORDS, MAX_WORDS):
            out["pair"] = d["index"]
        elif sh == (1, MAX_CANDS):
            out["cand"] = d["index"]
    return out


def encode_tensors(row: dict, s1_hits: list[dict]) -> tuple[list, list[dict], list[dict]]:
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
    fast_path_hits = []
    for h, hs in zip(s1_hits, raw_sets):
        # Blocked hits are suppressed and never consume a neural candidate slot.
        if h["is_blocked"]:
            continue
        wis = sorted({tid_to_wi[x] for x in hs if x in tid_to_wi and word_valid[0, tid_to_wi[x]] > 0})
        if len(wis) < 2:
            continue
        sp = sorted(hs)
        # Fast-path hits bypass the neural verifier and never get dropped by MAX_CANDS.
        if h["is_fast_path"]:
            fast_path_hits.append({**h, "token_ids": sp, "_wis": wis})
            continue
        if len(vh) >= MAX_CANDS:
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
        id_, icf, gp = compute_span_geom(toks, sp)
        is_cont = any(hs < other for other in raw_sets)
        cand_struct[0, ci] = np.asarray(
            build_struct_feats(str(h["tier"]), id_, icf, gp, len(wis), float(h["idiom_ratio"]), bool(h["is_basic_motion"]), bool(h["is_slot_or_refl"]), is_cont),
            dtype=np.float32,
        )
        vh.append({**h, "token_ids": sp, "_wis": wis})

    ids_arr = np.asarray([row["input_ids"]], dtype=np.int32)
    attn_arr = np.asarray([row["attention_mask"]], dtype=np.int32)
    return [ids_arr, attn_arr, wpm, word_valid, cand_mean, cand_start, cand_end, cand_ctx, cand_bin, cand_struct], vh, fast_path_hits


def _decode_row_phrases(
    fp_hits: list[dict],
    vh: list[dict],
    kept: list[int],
    tok_use,
    pair_use,
    cand_use,
    cfg: dict,
) -> tuple[list[list[int]], dict[tuple[int, ...], float]]:
    import numpy as np

    pool = [{"token_ids": h["token_ids"], "score": 100.0} for h in fp_hits]
    s1_keys: set[tuple[int, ...]] = {tuple(h["token_ids"]) for h in fp_hits}
    cand_logit_by_span: dict[tuple[int, ...], float] = {}
    for i, h in enumerate(vh):
        tup = tuple(h["token_ids"])
        s1_keys.add(tup)
        sc = float(cand_use[0, i])
        cand_logit_by_span[tup] = sc
        if sc >= float(cfg["s1_th"]):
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
    return sorted(sorted(c["token_ids"]) for c in dedup_by_score(pool)), cand_logit_by_span


def _ov_envelope_spans(
    tok_use,
    pair_use,
    kept: list[int],
    s1_keys: set[tuple[int, ...]],
    ov_th: float,
    delta: float,
) -> set[tuple[int, ...]]:
    import numpy as np

    n = len(kept)
    tok_shifted = tok_use[0, :n, 0] + delta
    pair_shifted = pair_use[0, :n, :n] + delta
    tp = sigmoid(tok_shifted).tolist()
    pp = sigmoid(pair_shifted).tolist()
    out: set[tuple[int, ...]] = set()
    for sp in decode_fixed_phrases(tp, pp, kept, 0.5, 0.5):
        tup = tuple(sorted(sp))
        if tup in s1_keys:
            continue
        wis = [kept.index(x) for x in sp if x in kept]
        sc = float(np.mean([tok_shifted[w] for w in wis])) if wis else 0.0
        if sc >= ov_th:
            out.add(tup)
    return out


def classify_phrase_mismatch(
    got_phrases: list[list[int]],
    exp_phrases: list[list[int]],
    cand_logit_by_span: dict[tuple[int, ...], float],
    s1_keys: set[tuple[int, ...]],
    kept: list[int],
    tok_use,
    pair_use,
    cfg: dict,
    borderline_margin: float,
    alt_phrases: list[list[int]] | None = None,
    fast_path_keys: set[tuple[int, ...]] | None = None,
) -> dict:
    """Classify a phrase mismatch as borderline only if verified by logit margin, +-margin OV envelope, or exact L4/L12 flip."""
    got_set = {tuple(sorted(sp)) for sp in got_phrases}
    exp_set = {tuple(sorted(sp)) for sp in exp_phrases}
    diff_spans = got_set ^ exp_set
    span_margins: dict[str, float] = {}

    if alt_phrases is not None and sorted(sorted(sp) for sp in alt_phrases) == sorted(sorted(sp) for sp in exp_phrases):
        return {"borderline": True, "reason": "l4_exit_flip", "margins": span_margins}

    if not diff_spans or tok_use is None:
        return {"borderline": False, "reason": "non_borderline", "margins": span_margins}

    ov_0: set[tuple[int, ...]] | None = None
    ov_hi: set[tuple[int, ...]] | None = None
    ov_lo: set[tuple[int, ...]] | None = None
    all_ok = True
    for sp in sorted(diff_spans):
        if fast_path_keys is not None and sp in fast_path_keys:
            # Dropped or extra fast_path span is never borderline, even with a duplicate candidate.
            all_ok = False
        elif sp in cand_logit_by_span:
            m = cand_logit_by_span[sp] - float(cfg["s1_th"])
            span_margins[str(list(sp))] = round(m, 4)
            if abs(m) > borderline_margin:
                all_ok = False
        elif sp in s1_keys:
            # Dropped or extra fast_path span is never borderline.
            all_ok = False
        elif cfg["use_ov"] and pair_use is not None:
            if ov_0 is None or ov_hi is None or ov_lo is None:
                ov_0 = _ov_envelope_spans(tok_use, pair_use, kept, s1_keys, float(cfg["ov_th"]), 0.0)
                ov_hi = _ov_envelope_spans(tok_use, pair_use, kept, s1_keys, float(cfg["ov_th"]), +borderline_margin)
                ov_lo = _ov_envelope_spans(tok_use, pair_use, kept, s1_keys, float(cfg["ov_th"]), -borderline_margin)
            if sp in got_set:
                sp_set = set(sp)
                ok = (sp in ov_0) and any(
                    (sp not in env) and not any((set(o) & sp_set) and (o not in exp_set) for o in env)
                    for env in (ov_lo, ov_hi)
                )
            else:
                ok = (sp not in ov_0) and ((sp in ov_lo) or (sp in ov_hi))
            span_margins[str(list(sp))] = round(borderline_margin if ok else 1.0, 4)
            if not ok:
                all_ok = False
        else:
            all_ok = False

    return {
        "borderline": all_ok,
        "reason": "threshold_margin" if all_ok else "non_borderline",
        "margins": span_margins,
    }


def verify_tar_archive(archive_path: Path, expected_files: tuple[str, ...]) -> None:
    """Reject hidden/AppleDouble entries, nested paths, symlinks, and missing or extra files."""
    names: list[str] = []
    with tarfile.open(archive_path, "r:gz") as tf:
        for member in tf.getmembers():
            raw_name = member.name
            if not member.isfile():
                raise ValueError(f"{archive_path.name}: non-regular tar entry rejected: {raw_name!r}")
            if raw_name.startswith("/") or ".." in raw_name.split("/") or "/" in raw_name or "\\" in raw_name:
                raise ValueError(f"{archive_path.name}: invalid or nested tar path rejected: {raw_name!r}")
            if raw_name.startswith("."):
                raise ValueError(f"{archive_path.name}: hidden or AppleDouble tar entry rejected: {raw_name!r}")
            names.append(raw_name)
    if len(names) != len(set(names)):
        raise ValueError(f"{archive_path.name}: duplicate tar entries found: {names}")
    if set(names) != set(expected_files):
        missing = sorted(set(expected_files) - set(names))
        extra = sorted(set(names) - set(expected_files))
        raise ValueError(f"{archive_path.name}: tar entry mismatch (missing={missing}, extra={extra})")


def _norm_smoke_phrase(text: str) -> str:
    return " ".join(text.replace("\u2019", "'").replace("\u2018", "'").lower().split())


def _find_tap_index(tokens: list[dict], tap_word: str | None, tap_occurrence: int = 0) -> int | None:
    if not tap_word:
        return None
    target = _norm_smoke_phrase(tap_word)
    seen = 0
    for idx, tok in enumerate(tokens):
        if _norm_smoke_phrase(str(tok.get("form", ""))) == target:
            if seen == tap_occurrence:
                return idx
            seen += 1
    return None


def _run_row_inference(
    row: dict,
    s1_hits: list[dict],
    cfg: dict,
    emb_reader: Emb4Reader,
    core_emb: Emb4Reader,
    lo,
    lo_in,
    lo_out,
    hi,
    hi_in,
    hi_out,
    tau: float,
    ov_max: float,
) -> tuple[list[list[int]], bool]:
    import numpy as np

    tens, vh, fp_hits = encode_tensors(row, s1_hits)
    kept = [int(x) for x in row["kept_token_ids"]]
    if not vh and not cfg["use_ov"]:
        pool = [{"token_ids": h["token_ids"], "score": 100.0} for h in fp_hits]
        return sorted(sorted(c["token_ids"]) for c in dedup_by_score(pool)), True
    embeds = emb_reader.embed_sequence_with_fallback_np(tens[0][0].tolist(), core_emb)
    for idx, arr in zip(lo_in, [embeds] + tens[1:]):
        lo.set_tensor(idx, arr)
    lo.invoke()
    h4 = np.asarray(lo.get_tensor(lo_out["h4"]))
    t4 = np.asarray(lo.get_tensor(lo_out["tok"]))
    p4 = np.asarray(lo.get_tensor(lo_out["pair"]))
    c4 = np.asarray(lo.get_tensor(lo_out["cand"]))

    s1_w = set()
    for h in vh:
        s1_w.update(h["_wis"])
    for h in fp_hits:
        s1_w.update(h["_wis"])
    non_s1 = [float(sigmoid(t4[0, wi, 0])) for wi in range(len(kept)) if wi not in s1_w]
    max_non_s1 = max(non_s1) if non_s1 else 0.0
    do_exit = all(abs(float(c4[0, i])) >= tau for i in range(len(vh))) and (
        (not cfg["use_ov"]) or (max_non_s1 < ov_max)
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
    got_phrases, _ = _decode_row_phrases(fp_hits, vh, kept, tok_use, pair_use, cand_use, cfg)
    return got_phrases, False


def run_smoke_suite(
    smoke_path: Path,
    tok: StandaloneMbpeTokenizer,
    matchers: dict[str, BinaryStage1Matcher],
    emb_readers: dict[str, Emb4Reader],
    core_emb: Emb4Reader,
    lang_cfgs: dict[str, dict],
    lo,
    lo_in,
    lo_out,
    hi,
    hi_in,
    hi_out,
    tau: float,
    ov_max: float,
) -> dict:
    """Evaluate real-book regression smoke cases end-to-end with optional semicolon clause narrowing."""
    cases = json.loads(smoke_path.read_text(encoding="utf-8"))
    failures: list[dict] = []
    passed = 0
    for case in cases:
        cid = str(case["id"])
        lang = str(case["lang"])
        text = str(case["text"])
        clause_split = bool(case.get("clause_split", False))
        tap_word = case.get("tap_word")
        tap_occ = int(case.get("tap_occurrence", 0))
        must_detect = [str(p) for p in case.get("must_detect", [])]
        must_not_detect = [str(p) for p in case.get("must_not_detect", [])]

        surf = tokenize_surface(text)
        if clause_split:
            tap_idx = _find_tap_index(surf, tap_word, tap_occ)
            if tap_idx is None:
                failures.append({"id": cid, "lang": lang, "reason": f"tap_word {tap_word!r} not found in text"})
                continue
            surf = clause_slice_for(surf, tap_idx)
        surf_capped = surf[:MAX_WORDS]
        words = [str(t["form"]) for t in surf_capped]
        token_ids = [int(t["id"]) for t in surf_capped]
        is_punct = [bool(t["isPunct"]) for t in surf_capped]
        input_ids, attn, spans, kept = tok.encode_words(words, token_ids)
        row = {
            "lang": lang,
            "text": text,
            "words": words,
            "token_ids": token_ids,
            "is_punct": is_punct,
            "input_ids": input_ids,
            "attention_mask": attn,
            "word_spans": spans,
            "kept_token_ids": kept,
        }
        s1_hits = [h for h in matchers[lang].match_tokens(surf_capped) if len(h["token_ids"]) >= 2]
        got_span_ids, _ = _run_row_inference(
            row, s1_hits, lang_cfgs[lang], emb_readers[lang], core_emb,
            lo, lo_in, lo_out, hi, hi_in, hi_out, tau, ov_max,
        )
        form_by_id = {int(t["id"]): str(t["form"]) for t in surf_capped}
        detected_raw = [" ".join(form_by_id[tid] for tid in sp if tid in form_by_id) for sp in got_span_ids]
        detected_norm = {_norm_smoke_phrase(p) for p in detected_raw}

        missing = [p for p in must_detect if _norm_smoke_phrase(p) not in detected_norm]
        unexpected = [p for p in must_not_detect if _norm_smoke_phrase(p) in detected_norm]
        if missing or unexpected:
            failures.append({
                "id": cid,
                "lang": lang,
                "text": text,
                "missing": missing,
                "unexpected": unexpected,
                "detected": detected_raw,
            })
        else:
            passed += 1
    return {"total": len(cases), "passed": passed, "failures": failures}


def main() -> int:
    import numpy as np
    from ai_edge_litert.interpreter import Interpreter

    parser = argparse.ArgumentParser(description="Verify modular UnifiedMweV4 v6+ LiteRT + core/delta EMB4 + MBPE v3 + MWE1 packs")
    parser.add_argument("--base-dir", required=True, type=Path)
    parser.add_argument("--langs-dir", required=True, type=Path)
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--base-archive", type=Path)
    parser.add_argument("--lang-archives-dir", type=Path)
    parser.add_argument("--version", default="v10")
    parser.add_argument("--max-base-mb", type=float, default=28.0)
    parser.add_argument("--max-lang-mb", type=float, default=6.5)
    parser.add_argument("--check-thresholds", type=Path)
    parser.add_argument("--eval-report", type=Path)
    parser.add_argument("--smoke-suite", type=Path)
    parser.add_argument("--strict-parity", action="store_true")
    parser.add_argument("--max-mismatches", type=int, default=0)
    parser.add_argument("--borderline-margin", type=float, default=0.35)
    parser.add_argument("--write-metrics", type=Path)
    args = parser.parse_args()

    for name in BASE_REQUIRED_FILES:
        p = args.base_dir / name
        if not p.is_file() or p.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty base asset: {p}")

    base_archive_mb = None
    if args.base_archive is not None:
        verify_tar_archive(args.base_archive, BASE_REQUIRED_FILES)
        base_archive_mb = args.base_archive.stat().st_size / (1024 * 1024)
        if base_archive_mb > args.max_base_mb:
            raise ValueError(f"Base archive {base_archive_mb:.2f} MB exceeds {args.max_base_mb:.2f} MB")

    base_cfg = json.loads((args.base_dir / "base_config.json").read_text(encoding="utf-8"))
    if base_cfg.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Expected base_config schema_version {SCHEMA_VERSION}, got {base_cfg.get('schema_version')}")
    if base_cfg.get("hidden_size") != HIDDEN_SIZE:
        raise ValueError(f"Expected hidden_size {HIDDEN_SIZE}, got {base_cfg.get('hidden_size')}")
    if base_cfg.get("languages") != list(ALL_12):
        raise ValueError(f"Expected base_config languages {list(ALL_12)}, got {base_cfg.get('languages')}")
    if base_cfg.get("model_version") != args.version:
        raise ValueError(f"Expected base_config model_version {args.version}, got {base_cfg.get('model_version')}")

    lo_path = args.base_dir / "mwe_v4_L0_L4_noemb_int8.tflite"
    core_emb_path = args.base_dir / "emb_core.bin"
    expected_compat = compute_compat_id(args.base_dir, base_cfg)
    if base_cfg.get("compat_id") != expected_compat:
        raise ValueError(f"base_config.json compat_id mismatch: {base_cfg.get('compat_id')} != {expected_compat}")

    core_emb_raw = core_emb_path.read_bytes()
    core_emb_info = verify_emb4_bytes(core_emb_raw)
    if core_emb_info["hiddenSize"] != HIDDEN_SIZE:
        raise ValueError(f"emb_core.bin hiddenSize {core_emb_info['hiddenSize']} != {HIDDEN_SIZE}")
    if core_emb_info["blockSize"] != 32:
        raise ValueError(f"emb_core.bin blockSize {core_emb_info['blockSize']} != 32")
    core_emb = Emb4Reader(core_emb_raw)
    if core_emb.token_ids[core_emb.unk_row_idx] != 3:
        raise ValueError(f"emb_core.bin UNK row points to token {core_emb.token_ids[core_emb.unk_row_idx]}, expected 3")

    mbpe_info = verify_mbpe_binary(args.base_dir / "mwe_bpe.bin")

    expected_thresh = json.loads(args.check_thresholds.read_text(encoding="utf-8")) if args.check_thresholds else None
    if expected_thresh is not None:
        for k in ("schema_version", "seq_len", "max_words", "max_cands", "struct_feat_dim", "hidden_size", "early_exit_tau", "early_exit_ov_max"):
            if base_cfg.get(k) != expected_thresh.get(k):
                raise ValueError(f"base_config.json mismatch on {k}: {base_cfg.get(k)} != {expected_thresh.get(k)}")

    eval_report = json.loads(args.eval_report.read_text(encoding="utf-8")) if args.eval_report and args.eval_report.is_file() else None

    emb_readers: dict[str, Emb4Reader] = {}
    matchers: dict[str, BinaryStage1Matcher] = {}
    lang_cfgs: dict[str, dict] = {}
    lang_metrics: dict[str, dict] = {}
    for lang in ALL_12:
        ldir = args.langs_dir / lang
        for name in LANG_REQUIRED_FILES:
            p = ldir / name
            if not p.is_file() or p.stat().st_size == 0:
                raise FileNotFoundError(f"Missing or empty {lang} asset: {p}")

        l_archive_mb = None
        if args.lang_archives_dir is not None:
            arc = args.lang_archives_dir / f"contauri-mwe-lang-{lang}-{args.version}.tar.gz"
            verify_tar_archive(arc, LANG_REQUIRED_FILES)
            l_archive_mb = arc.stat().st_size / (1024 * 1024)
            if l_archive_mb > args.max_lang_mb:
                raise ValueError(f"{lang} archive {l_archive_mb:.2f} MB exceeds {args.max_lang_mb:.2f} MB")

        l_cfg = json.loads((ldir / "thresholds.json").read_text(encoding="utf-8"))
        if l_cfg.get("schema_version") != SCHEMA_VERSION or l_cfg.get("lang") != lang:
            raise ValueError(f"Invalid thresholds.json for {lang}: {l_cfg}")
        if l_cfg.get("compat_id") != expected_compat:
            raise ValueError(f"{lang} compat_id mismatch: {l_cfg.get('compat_id')} != {expected_compat}")
        if expected_thresh is not None:
            exp_l = expected_thresh["per_lang"][lang]
            for k in ("s1_th", "ov_th", "use_ov"):
                if l_cfg.get(k) != exp_l.get(k):
                    raise ValueError(f"{lang} thresholds.json mismatch on {k}: {l_cfg.get(k)} != {exp_l.get(k)}")
        lang_cfgs[lang] = l_cfg

        emb_raw = (ldir / "emb.bin").read_bytes()
        emb_info = verify_emb4_bytes(emb_raw)
        if emb_info["hiddenSize"] != HIDDEN_SIZE:
            raise ValueError(f"{lang} EMB4 hiddenSize {emb_info['hiddenSize']} != {HIDDEN_SIZE}")
        if emb_info["blockSize"] != 32:
            raise ValueError(f"{lang} EMB4 blockSize {emb_info['blockSize']} != 32")
        emb_reader_l = Emb4Reader(emb_raw)
        if emb_reader_l.token_ids[emb_reader_l.unk_row_idx] != 3:
            raise ValueError(f"{lang} EMB4 UNK row points to token {emb_reader_l.token_ids[emb_reader_l.unk_row_idx]}, expected 3")
        emb_readers[lang] = emb_reader_l

        s1_path = ldir / "stage1.bin"
        s1_info = verify_mwe1_bytes(s1_path.read_bytes())
        if s1_info["langCount"] != 1:
            raise ValueError(f"{lang} stage1.bin must contain 1 language, got {s1_info['langCount']}")
        reader = Mwe1Reader(s1_path)
        matchers[lang] = BinaryStage1Matcher(lang, reader.slice_for(lang))

        entry = {
            "archiveMb": round(l_archive_mb, 2) if l_archive_mb is not None else None,
            "embDeltaRawMb": round(len(emb_raw) / (1024 * 1024), 2),
            "embDeltaVocab": emb_info["vocabCount"],
            "stage1RawMb": round(s1_path.stat().st_size / (1024 * 1024), 2),
        }
        if eval_report and lang in eval_report.get("langs", {}):
            er_l = eval_report["langs"][lang]
            entry["extraOovPct"] = er_l.get("extraOovPct")
        if eval_report:
            gold_for_lang = {
                k: v.get("modular_v4")
                for k, v in eval_report.get("gold_modeB", {}).items()
                if v.get("lang") == lang
            }
            if gold_for_lang:
                entry["gold"] = gold_for_lang
        lang_metrics[lang] = entry

    lo = Interpreter(model_path=str(lo_path))
    hi = Interpreter(model_path=str(args.base_dir / "mwe_v4_L4_L12_int8.tflite"))
    lo.allocate_tensors()
    hi.allocate_tensors()
    lo_in, lo_out = map_inputs(lo), map_outputs(lo)
    hi_in, hi_out = map_inputs(hi), map_outputs(hi)

    tau = float(base_cfg["early_exit_tau"])
    ov_max = float(base_cfg["early_exit_ov_max"])
    rows = json.loads(args.fixture.read_text(encoding="utf-8"))
    emb_matches = 0
    s1_matches = 0
    phrase_matches = 0
    neural_rows = 0
    skipped_rows = 0
    neural_exited = 0
    neural_lats = []
    mismatches = []

    for row in rows:
        lang = row["lang"]
        cfg = lang_cfgs[lang]
        emb_reader = emb_readers[lang]

        probe_ids = row.get("emb_probe_token_ids", [])
        probe_vals = row.get("emb_probe_values", [])
        probe_dims = [int(d) for d in row.get("emb_probe_dims", [])]
        row_emb_ok = bool(probe_ids) and len(probe_ids) == len(probe_vals)
        for tid, exp_head in zip(probe_ids, probe_vals):
            full_vec = emb_reader.dequantize_token_with_fallback_list(int(tid), core_emb)
            got = [full_vec[d] for d in probe_dims] if probe_dims else full_vec[: len(exp_head)]
            if not exp_head or len(got) != len(exp_head) or max((abs(g - float(e)) for g, e in zip(got, exp_head)), default=0.0) > 1e-5:
                row_emb_ok = False
                break
        if row_emb_ok:
            emb_matches += 1
        else:
            mismatches.append({"kind": "emb4", "lang": lang, "text": row["text"]})

        toks = [{"id": int(tid), "form": str(w), "isPunct": bool(p)} for tid, w, p in zip(row["token_ids"], row["words"], row["is_punct"])][:MAX_WORDS]
        s1_hits = [h for h in matchers[lang].match_tokens(toks) if len(h["token_ids"]) >= 2]
        got_s1 = sorted(sorted(h["token_ids"]) for h in s1_hits)
        exp_s1 = sorted(sorted(int(x) for x in sp) for sp in row["stage1_spans"])
        if got_s1 == exp_s1:
            s1_matches += 1
        else:
            mismatches.append({"kind": "stage1", "lang": lang, "expected": exp_s1, "actual": got_s1, "text": row["text"]})

        tens, vh, fp_hits = encode_tensors(row, s1_hits)
        l4_exit_borderline = False
        cand_logit_by_span: dict[tuple[int, ...], float] = {}
        tok_use = None
        pair_use = None
        kept = [int(x) for x in row["kept_token_ids"]]
        fp_keys: set[tuple[int, ...]] = {tuple(sorted(h["token_ids"])) for h in fp_hits}
        s1_keys: set[tuple[int, ...]] = set(fp_keys)
        if not vh and not cfg["use_ov"]:
            pool = [{"token_ids": h["token_ids"], "score": 100.0} for h in fp_hits]
            got_phrases = sorted(sorted(c["token_ids"]) for c in dedup_by_score(pool))
            skipped_rows += 1
        else:
            neural_rows += 1
            t0 = time.perf_counter()
            embeds = emb_reader.embed_sequence_with_fallback_np(tens[0][0].tolist(), core_emb)
            for idx, arr in zip(lo_in, [embeds] + tens[1:]):
                lo.set_tensor(idx, arr)
            lo.invoke()
            h4 = np.asarray(lo.get_tensor(lo_out["h4"]))
            t4 = np.asarray(lo.get_tensor(lo_out["tok"]))
            p4 = np.asarray(lo.get_tensor(lo_out["pair"]))
            c4 = np.asarray(lo.get_tensor(lo_out["cand"]))

            s1_w = set()
            for h in vh:
                s1_w.update(h["_wis"])
            for h in fp_hits:
                s1_w.update(h["_wis"])
            non_s1 = [float(sigmoid(t4[0, wi, 0])) for wi in range(len(kept)) if wi not in s1_w]
            max_non_s1 = max(non_s1) if non_s1 else 0.0
            do_exit = all(abs(float(c4[0, i])) >= tau for i in range(len(vh))) and (
                (not cfg["use_ov"]) or (max_non_s1 < ov_max)
            )
            l4_exit_borderline = any(abs(abs(float(c4[0, i])) - tau) <= args.borderline_margin for i in range(len(vh))) or (
                bool(cfg["use_ov"]) and bool(non_s1) and abs(max_non_s1 - ov_max) <= 0.08
            )
            if do_exit:
                neural_exited += 1
                tok_use, pair_use, cand_use = t4, p4, c4
            else:
                for idx, arr in zip(hi_in, [h4] + tens[1:]):
                    hi.set_tensor(idx, arr)
                hi.invoke()
                tok_use = np.asarray(hi.get_tensor(hi_out["tok"]))
                pair_use = np.asarray(hi.get_tensor(hi_out["pair"]))
                cand_use = np.asarray(hi.get_tensor(hi_out["cand"]))
            neural_lats.append((time.perf_counter() - t0) * 1000.0)

            got_phrases, cand_logit_by_span = _decode_row_phrases(
                fp_hits, vh, kept, tok_use, pair_use, cand_use, cfg
            )

        exp_phrases = sorted(sorted(int(x) for x in sp) for sp in row["phrases"])
        if got_phrases == exp_phrases:
            phrase_matches += 1
        else:
            alt_phrases = None
            if l4_exit_borderline and tok_use is not None:
                if do_exit:
                    for idx, arr in zip(hi_in, [h4] + tens[1:]):
                        hi.set_tensor(idx, arr)
                    hi.invoke()
                    alt_t = np.asarray(hi.get_tensor(hi_out["tok"]))
                    alt_p = np.asarray(hi.get_tensor(hi_out["pair"]))
                    alt_c = np.asarray(hi.get_tensor(hi_out["cand"]))
                else:
                    alt_t, alt_p, alt_c = t4, p4, c4
                alt_phrases, _ = _decode_row_phrases(
                    fp_hits, vh, kept, alt_t, alt_p, alt_c, cfg
                )
            verdict = classify_phrase_mismatch(
                got_phrases=got_phrases,
                exp_phrases=exp_phrases,
                cand_logit_by_span=cand_logit_by_span,
                s1_keys=fp_keys | set(cand_logit_by_span.keys()),
                kept=kept,
                tok_use=tok_use,
                pair_use=pair_use,
                cfg=cfg,
                borderline_margin=args.borderline_margin,
                alt_phrases=alt_phrases,
                fast_path_keys=fp_keys,
            )
            mismatches.append({
                "kind": "phrases",
                "lang": lang,
                "borderline": verdict["borderline"],
                "reason": verdict["reason"],
                "margins": verdict["margins"],
                "expected": exp_phrases,
                "actual": got_phrases,
                "text": row["text"],
            })

    ls = sorted(neural_lats)
    p50 = ls[len(ls) // 2] if ls else 0.0
    p95 = ls[min(len(ls) - 1, math.ceil(0.95 * len(ls)) - 1)] if ls else 0.0
    smoke_result = None
    if args.smoke_suite is not None:
        tok = StandaloneMbpeTokenizer(args.base_dir / "mwe_bpe.bin")
        smoke_result = run_smoke_suite(
            args.smoke_suite, tok, matchers, emb_readers, core_emb, lang_cfgs,
            lo, lo_in, lo_out, hi, hi_in, hi_out, tau, ov_max,
        )
    metrics = {
        "schemaVersion": SCHEMA_VERSION,
        "version": args.version,
        "compatId": expected_compat,
        "totalRows": len(rows),
        "neuralRows": neural_rows,
        "skippedRows": skipped_rows,
        "embMatches": emb_matches,
        "stage1Matches": s1_matches,
        "phraseMatches": phrase_matches,
        "mismatchCount": len(mismatches),
        "neuralEarlyExitPct": round(neural_exited / max(1, neural_rows) * 100.0, 1),
        "baseArchiveMb": round(base_archive_mb, 2) if base_archive_mb is not None else None,
        "loNoEmbRawMb": round(lo_path.stat().st_size / (1024 * 1024), 2),
        "hiRawMb": round((args.base_dir / "mwe_v4_L4_L12_int8.tflite").stat().st_size / (1024 * 1024), 2),
        "embCoreRawMb": round(len(core_emb_raw) / (1024 * 1024), 2),
        "embCoreVocab": core_emb_info["vocabCount"],
        "mbpe": mbpe_info,
        "languages": lang_metrics,
        "neuralP50Ms": round(p50, 2),
        "neuralP95Ms": round(p95, 2),
        "mismatches": mismatches,
    }
    if smoke_result is not None:
        metrics["smokeSuite"] = smoke_result
    print(json.dumps(metrics, indent=2))
    if args.write_metrics is not None:
        args.write_metrics.parent.mkdir(parents=True, exist_ok=True)
        args.write_metrics.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    if smoke_result is not None and smoke_result["failures"]:
        print(f"FAIL: {len(smoke_result['failures'])}/{smoke_result['total']} smoke suite failures", file=sys.stderr)
        return 1
    if args.strict_parity:
        fatal = [m for m in mismatches if m["kind"] != "phrases"]
        phrase_diffs = [m for m in mismatches if m["kind"] == "phrases"]
        non_borderline = [m for m in phrase_diffs if not m.get("borderline", False)]
        if fatal:
            print(f"FAIL: {len(fatal)} fatal non-phrase mismatches (emb4/stage1 require 0)", file=sys.stderr)
            return 1
        if non_borderline:
            print(f"FAIL: {len(non_borderline)} non-borderline phrase mismatches (borderline margin={args.borderline_margin})", file=sys.stderr)
            return 1
        if len(phrase_diffs) > args.max_mismatches:
            print(f"FAIL: {len(phrase_diffs)} borderline phrase mismatches (max allowed: {args.max_mismatches})", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
