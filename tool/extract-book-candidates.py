#!/usr/bin/env python3
"""Run the shipped INT8 LiteRT model over real book sentences and extract candidate spans.

Produces:
  - data/books/all_candidates/<lang>.json: every span above discovery floor (exact logit stats)
  - data/books/judge_sample/<lang>.json: stratified sample (~200 spans/lang) for LLM judging
  - data/books/yield_summary.json: real-book yield per 20-sentence page across logit steps

Requires: ai-edge-litert, numpy, transformers (with cached jhu-clsp/mmBERT-small tokenizer).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "train"))
from export_litert_v3 import SEQ_LEN, MAX_WORDS, make_fixed_inputs, sigmoid  # noqa: E402
from model import decode_fixed_phrases  # noqa: E402

SURFACE_RE = re.compile(
    r"[^\W\d_]+(?:[·'\u2019-][^\W\d_]+)*|\d+(?:[.,:/-]\d+)*|[^\s\w]",
    re.UNICODE,
)
WORD_CHAR_RE = re.compile(r"[\w]", re.UNICODE)

DISCOVERY_TOK_LOGIT = 0.5
DISCOVERY_PAIR_LOGIT = -0.6
SWEEP_TOK_LOGITS = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)


def tokenize_surface(text: str) -> list[dict[str, object]]:
    out = []
    next_id = 1
    for m in SURFACE_RE.finditer(text):
        form = m.group(0)
        is_punct = not bool(WORD_CHAR_RE.search(form))
        out.append({"id": next_id, "form": form, "isPunct": is_punct})
        next_id += 1
    return out


def format_phrase(words_by_id: dict[int, str], token_ids: list[int]) -> tuple[str, bool]:
    sorted_ids = sorted(token_ids)
    runs: list[list[str]] = []
    cur: list[str] = []
    prev_id = None
    for tid in sorted_ids:
        w = words_by_id.get(tid, "")
        if not w:
            continue
        if prev_id is None or tid == prev_id + 1:
            cur.append(w)
        else:
            runs.append(cur)
            cur = [w]
        prev_id = tid
    if cur:
        runs.append(cur)
    is_disc = len(runs) > 1
    phrase = " \u2026 ".join(" ".join(r) for r in runs)
    return phrase, is_disc


def span_stats(
    tok_logits: np.ndarray,
    pair_logits: np.ndarray,
    kept_ids: list[int],
    span_tids: list[int],
) -> dict[str, object]:
    pos_by_id = {tid: idx for idx, tid in enumerate(kept_ids)}
    positions = [pos_by_id[tid] for tid in span_tids if tid in pos_by_id]
    t_vals = [float(tok_logits[p]) for p in positions]
    p_vals = []
    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            a, b = positions[i], positions[j]
            p_vals.append(float(pair_logits[a, b] if a < b else pair_logits[b, a]))
    return {
        "tok_logits": [round(v, 4) for v in t_vals],
        "min_tok_logit": round(min(t_vals), 4),
        "max_tok_logit": round(max(t_vals), 4),
        "min_pair_logit": round(min(p_vals), 4) if p_vals else 0.0,
        "mean_pair_logit": round(sum(p_vals) / len(p_vals), 4) if p_vals else 0.0,
    }


def resolve_tensors(interpreter: Interpreter) -> tuple[int, int, int, int, int]:
    in_d = interpreter.get_input_details()
    out_d = interpreter.get_output_details()
    ids_idx = attn_idx = pool_idx = -1
    for d in in_d:
        sh = [int(v) for v in d["shape"]]
        if sh == [1, MAX_WORDS, SEQ_LEN]:
            pool_idx = d["index"]
        elif sh == [1, SEQ_LEN]:
            if "args_0" in d["name"] or ids_idx == -1:
                if ids_idx != -1 and "args_0" in d["name"]:
                    attn_idx = ids_idx
                ids_idx = d["index"]
            else:
                attn_idx = d["index"]
    tok_idx = pair_idx = -1
    for d in out_d:
        sh = [int(v) for v in d["shape"]]
        if sh == [1, MAX_WORDS, 2]:
            tok_idx = d["index"]
        elif sh == [1, MAX_WORDS, MAX_WORDS]:
            pair_idx = d["index"]
    return ids_idx, attn_idx, pool_idx, tok_idx, pair_idx


def passes_threshold(
    cand: dict[str, object], tok_logit_thresh: float, pair_logit_thresh: float
) -> bool:
    t_vals = cand["tok_logits"]
    soft_prob = float(sigmoid(np.array(tok_logit_thresh))) * 0.8
    probs = [float(sigmoid(np.array(v))) for v in t_vals]
    if min(probs) < soft_prob:
        return False
    if max(t_vals) < tok_logit_thresh:
        return False
    return float(cand["mean_pair_logit"]) >= pair_logit_thresh and float(
        cand["min_pair_logit"]
    ) >= float(sigmoid_inv_ratio(pair_logit_thresh, 0.70))


def sigmoid_inv_ratio(logit: float, ratio: float) -> float:
    p = float(sigmoid(np.array(logit))) * ratio
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


def stratified_sample(
    candidates: list[dict[str, object]], rng: random.Random, hp_n: int = 60, mid_n: int = 100, low_n: int = 40
) -> tuple[list[dict[str, object]], dict[str, int]]:
    hp = [c for c in candidates if c["stratum"] == "hp"]
    mid = [c for c in candidates if c["stratum"] == "f1_to_hp"]
    low = [c for c in candidates if c["stratum"] == "floor_to_f1"]
    strata_sizes = {"hp": len(hp), "f1_to_hp": len(mid), "floor_to_f1": len(low)}
    rng.shuffle(hp)
    rng.shuffle(mid)
    rng.shuffle(low)
    picked = hp[:hp_n] + mid[:mid_n] + low[:low_n]
    # Top up unused quota from mid then hp then low if any bucket is small.
    target = hp_n + mid_n + low_n
    if len(picked) < target:
        picked_ids = {c["id"] for c in picked}
        remainder = [c for c in (mid + hp + low) if c["id"] not in picked_ids]
        picked.extend(remainder[: target - len(picked)])
    return picked, strata_sizes


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract MWE candidates from real book sentences")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--thresholds", default=REPO_ROOT / "config" / "thresholds.json", type=Path)
    parser.add_argument("--sentences-dir", default=REPO_ROOT / "data" / "books" / "sentences", type=Path)
    parser.add_argument("--out-dir", default=REPO_ROOT / "data" / "books", type=Path)
    parser.add_argument("--langs", default="", help="Comma-separated languages (default: all present)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    thresholds = json.loads(args.thresholds.read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained("jhu-clsp/mmBERT-small", local_files_only=True)
    pad_id = tok.pad_token_id or 0
    interp = Interpreter(model_path=str(args.model))
    interp.allocate_tensors()
    ids_idx, attn_idx, pool_idx, tok_idx, pair_idx = resolve_tensors(interp)

    all_dir = args.out_dir / "all_candidates"
    sample_dir = args.out_dir / "judge_sample"
    all_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)

    disc_tok_prob = float(sigmoid(np.array(DISCOVERY_TOK_LOGIT)))
    disc_pair_prob = float(sigmoid(np.array(DISCOVERY_PAIR_LOGIT)))

    lang_files = sorted(args.sentences_dir.glob("*.json"))
    if args.langs:
        wanted = {x.strip() for x in args.langs.split(",") if x.strip()}
        lang_files = [p for p in lang_files if p.stem in wanted]

    rng = random.Random(args.seed)
    summary_rows = []
    print(
        "| Lang | Sents | HP tok/pair | HP /20s | F1 /20s | >=2.0 /20s | >=2.5 /20s | >=3.0 /20s | Floor | Sample |"
    )
    print(
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )

    for lf in lang_files:
        lang = lf.stem
        rows = json.loads(lf.read_text(encoding="utf-8"))
        thresh_key = thresholds["app_lang_map"][lang]
        lcfg = thresholds["per_lang"][thresh_key]
        hp_tok_p, hp_pair_p = float(lcfg["hp"][0]), float(lcfg["hp"][1])
        hp_tok_l, hp_pair_l = float(lcfg["hp_logits"][0]), float(lcfg["hp_logits"][1])
        f1_tok_p, f1_pair_p = float(lcfg["f1"][0]), float(lcfg["f1"][1])

        candidates: list[dict[str, object]] = []
        scored_count = 0
        hp_total = 0
        f1_total = 0
        step_counts = {str(t): 0 for t in SWEEP_TOK_LOGITS}
        c_idx = 0

        for row in rows:
            tokens = tokenize_surface(row["text"])
            if len(tokens) < 2 or len(tokens) > MAX_WORDS:
                continue
            item_list = make_fixed_inputs(tok, [{"tokens": tokens}], pad_id)
            if not item_list:
                continue
            it = item_list[0]
            scored_count += 1
            interp.set_tensor(ids_idx, it["input_ids"].astype(np.int32))
            interp.set_tensor(attn_idx, it["attention_mask"].astype(np.int32))
            interp.set_tensor(pool_idx, it["word_pool"].astype(np.float32))
            interp.invoke()
            o0 = interp.get_tensor(tok_idx)[0]
            o1 = interp.get_tensor(pair_idx)[0]
            tok_l = o0[:, 0] if o0.shape == (MAX_WORDS, 2) else o1[:, 0]
            pair_l = o1 if o1.shape == (MAX_WORDS, MAX_WORDS) else o0
            kept = [int(x) for x in it["token_ids"]]
            n = len(kept)
            tok_p = sigmoid(tok_l[:n]).tolist()
            pair_p = sigmoid(pair_l[:n, :n]).tolist()

            hp_spans = {tuple(sp) for sp in decode_fixed_phrases(tok_p, pair_p, kept, hp_tok_p, hp_pair_p)}
            f1_spans = {tuple(sp) for sp in decode_fixed_phrases(tok_p, pair_p, kept, f1_tok_p, f1_pair_p)}
            disc_spans = decode_fixed_phrases(tok_p, pair_p, kept, disc_tok_prob, disc_pair_prob)
            hp_total += len(hp_spans)
            f1_total += len(f1_spans)

            # Also count exact decoder yield at intermediate token logit steps (pair fixed at hp_pair_p)
            for tl in SWEEP_TOK_LOGITS:
                tp = float(sigmoid(np.array(tl)))
                step_counts[str(tl)] += len(decode_fixed_phrases(tok_p, pair_p, kept, tp, hp_pair_p))

            words_by_id = {int(t["id"]): str(t["form"]) for t in tokens}
            for sp in disc_spans:
                sp_t = tuple(sp)
                phrase, is_disc = format_phrase(words_by_id, list(sp_t))
                if not phrase:
                    continue
                c_idx += 1
                stats = span_stats(tok_l[:n], pair_l[:n, :n], kept, list(sp_t))
                in_hp = sp_t in hp_spans
                in_f1 = sp_t in f1_spans
                stratum = "hp" if in_hp else ("f1_to_hp" if in_f1 else "floor_to_f1")
                candidates.append(
                    {
                        "id": f"{lang}-c{c_idx:04d}",
                        "lang": lang,
                        "book": row["book"],
                        "sentence": row["text"],
                        "phrase": phrase,
                        "tokenIds": list(sp_t),
                        "isDiscontinuous": is_disc,
                        "in_current_hp": in_hp,
                        "in_current_f1": in_f1,
                        "stratum": stratum,
                        **stats,
                    }
                )

        (all_dir / f"{lang}.json").write_text(json.dumps(candidates, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        sample, strata_sizes = stratified_sample(candidates, rng)
        sample_payload = {
            "lang": lang,
            "scoredSentences": scored_count,
            "currentHpLogits": [hp_tok_l, hp_pair_l],
            "currentF1Logits": [float(lcfg["f1_logits"][0]), float(lcfg["f1_logits"][1])],
            "strataSizes": strata_sizes,
            "hpTotal": hp_total,
            "f1Total": f1_total,
            "stepCountsAtHpPair": step_counts,
            "samples": sample,
        }
        (sample_dir / f"{lang}.json").write_text(json.dumps(sample_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        per20 = lambda c: round((c / max(1, scored_count)) * 20.0, 2)
        summary_rows.append(
            {
                "lang": lang,
                "scoredSentences": scored_count,
                "hpLogits": [hp_tok_l, hp_pair_l],
                "hpPer20": per20(hp_total),
                "f1Per20": per20(f1_total),
                "stepPer20": {k: per20(v) for k, v in step_counts.items()},
                "floorCount": len(candidates),
                "sampleCount": len(sample),
                "strataSizes": strata_sizes,
            }
        )
        print(
            f"| `{lang}` | {scored_count} | {hp_tok_l:.1f} / {hp_pair_l:.1f} | "
            f"{per20(hp_total):.2f} | {per20(f1_total):.2f} | "
            f"{per20(step_counts['2.0']):.2f} | {per20(step_counts['2.5']):.2f} | {per20(step_counts['3.0']):.2f} | "
            f"{len(candidates)} | {len(sample)} |"
        )

    out_summary = args.out_dir / "yield_summary.json"
    out_summary.write_text(json.dumps(summary_rows, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
