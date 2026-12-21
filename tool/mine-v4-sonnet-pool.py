#!/usr/bin/env python3
"""Mine 12,000 high-leverage Student v4 training sentences using Student v3 INT8 LiteRT.

Buckets each scanned sentence into:
  - hard_trigger (40%): >=2 spans, discontinuous span, or span containing a reflexive/prep cue
  - borderline (35%): max token logit in [0.2, 3.8]
  - zero_or_prose (25%): remaining sentences (catches false negatives v3 missed)

Outputs <artifacts-dir>/data/v4/to_label/<lang>.json (without leaking v3 predictions to the labeller).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "train"))
sys.path.insert(0, str(REPO_ROOT / "tool"))
from export_litert_v3 import MAX_WORDS, make_fixed_inputs, sigmoid  # noqa: E402
from model import decode_fixed_phrases  # noqa: E402

SURFACE_RE = re.compile(
    r"[^\W\d_]+(?:[·'\u2019-][^\W\d_]+)*|\d+(?:[.,:/-]\d+)*|[^\s\w]",
    re.UNICODE,
)
WORD_CHAR_RE = re.compile(r"[\w]", re.UNICODE)

REFLEXIVE_OR_PREP_RE = re.compile(
    r"(?:^|\s)(?:se|si|es|się|sich|me|te|nos|os|mi|ti|ci|vi|sig|mig|dig|"
    r"at|for|out|down|up|away|in|on|to|of|de|à|en|na|por|con|om|på|"
    r"від|за|от|к|в|у)(?:\s|$)",
    re.IGNORECASE | re.UNICODE,
)

DEFAULT_QUOTAS = {
    "es": 1300,
    "pt": 1300,
    "en": 1300,
    "ca": 1300,
    "pl": 1300,
    "sv": 1000,
    "it": 1000,
    "fr": 1000,
    "de": 625,
    "nl": 625,
    "ru": 625,
    "uk": 625,
}

DISC_TOK_LOGIT = 0.5
DISC_PAIR_LOGIT = -0.6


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
    return " \u2026 ".join(" ".join(r) for r in runs), len(runs) > 1


def resolve_tensors(interpreter: Interpreter) -> tuple[int, int, int, int, int]:
    in_d = interpreter.get_input_details()
    out_d = interpreter.get_output_details()
    ids_idx = attn_idx = pool_idx = -1
    for d in in_d:
        sh = [int(v) for v in d["shape"]]
        if len(sh) == 3:
            pool_idx = d["index"]
        elif len(sh) == 2:
            if "args_0" in d["name"] or ids_idx == -1:
                if ids_idx != -1 and "args_0" in d["name"]:
                    attn_idx = ids_idx
                ids_idx = d["index"]
            else:
                attn_idx = d["index"]
    tok_idx = pair_idx = -1
    for d in out_d:
        sh = [int(v) for v in d["shape"]]
        if len(sh) == 3 and sh[2] == 2:
            tok_idx = d["index"]
        elif len(sh) == 3 and sh[1] == sh[2]:
            pair_idx = d["index"]
    return ids_idx, attn_idx, pool_idx, tok_idx, pair_idx


def main() -> int:
    parser = argparse.ArgumentParser(description="Mine 12k high-leverage v4 training sentences")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--artifacts-dir", required=True, type=Path)
    parser.add_argument("--max-scan", type=int, default=3500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--langs", default="")
    args = parser.parse_args()

    in_dir = args.artifacts_dir / "data" / "v4" / "raw_candidates"
    out_dir = args.artifacts_dir / "data" / "v4" / "to_label"
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained("jhu-clsp/mmBERT-small", local_files_only=True)
    pad_id = tok.pad_token_id or 0
    interp = Interpreter(model_path=str(args.model))
    interp.allocate_tensors()
    ids_idx, attn_idx, pool_idx, tok_idx, pair_idx = resolve_tensors(interp)

    disc_tok_prob = float(sigmoid(np.array(DISC_TOK_LOGIT)))
    disc_pair_prob = float(sigmoid(np.array(DISC_PAIR_LOGIT)))

    langs = list(DEFAULT_QUOTAS.keys())
    if args.langs:
        wanted = {x.strip() for x in args.langs.split(",") if x.strip()}
        langs = [l for l in langs if l in wanted]

    rng = random.Random(args.seed)
    summary = []
    print("| Lang | Scanned | Hard | Border | Zero/Prose | Sampled | Hard picked | Border picked | Zero picked |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")

    for lang in langs:
        src_path = in_dir / f"{lang}.json"
        if not src_path.exists():
            print(f"Missing {src_path}", file=sys.stderr)
            continue
        rows = json.loads(src_path.read_text(encoding="utf-8"))
        rng.shuffle(rows)
        # Keep Gutenberg prose prioritized when capping max_scan.
        books = [r for r in rows if str(r.get("source", "")).startswith("gutenberg:")]
        pool = [r for r in rows if not str(r.get("source", "")).startswith("gutenberg:")]
        scan_rows = (books + pool)[: args.max_scan]

        hard: list[dict] = []
        border: list[dict] = []
        zero: list[dict] = []
        scanned = 0

        for row in scan_rows:
            tokens = tokenize_surface(row["text"])
            if len(tokens) < 4 or len(tokens) > MAX_WORDS:
                continue
            item_list = make_fixed_inputs(tok, [{"tokens": tokens}], pad_id)
            if not item_list:
                continue
            it = item_list[0]
            scanned += 1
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
            max_tok_l = float(np.max(tok_l[:n])) if n > 0 else -10.0

            spans = decode_fixed_phrases(tok_p, pair_p, kept, disc_tok_prob, disc_pair_prob)
            words_by_id = {int(t["id"]): str(t["form"]) for t in tokens}
            v3_phrases: list[str] = []
            has_disc = False
            has_cue = False
            for sp in spans:
                phrase, is_disc = format_phrase(words_by_id, list(sp))
                if not phrase:
                    continue
                v3_phrases.append(phrase)
                if is_disc:
                    has_disc = True
                if REFLEXIVE_OR_PREP_RE.search(phrase):
                    has_cue = True

            rec = {
                "id": row["id"],
                "lang": lang,
                "source": row["source"],
                "text": row["text"],
                "max_tok_logit": round(max_tok_l, 4),
                "v3_phrases": v3_phrases,
            }
            if len(v3_phrases) >= 2 or has_disc or (len(v3_phrases) >= 1 and has_cue):
                rec["bucket"] = "hard_trigger"
                hard.append(rec)
            elif 0.2 <= max_tok_l <= 3.8:
                rec["bucket"] = "borderline"
                border.append(rec)
            else:
                rec["bucket"] = "zero_or_prose"
                zero.append(rec)

        quota = DEFAULT_QUOTAS[lang]
        q_hard = int(round(quota * 0.40))
        q_border = int(round(quota * 0.35))
        q_zero = quota - q_hard - q_border

        rng.shuffle(hard)
        rng.shuffle(border)
        # Prefer Gutenberg prose in zero_or_prose bucket first.
        zero_books = [r for r in zero if str(r["source"]).startswith("gutenberg:")]
        zero_pool = [r for r in zero if not str(r["source"]).startswith("gutenberg:")]
        rng.shuffle(zero_books)
        rng.shuffle(zero_pool)
        zero_ordered = zero_books + zero_pool

        picked_hard = hard[:q_hard]
        picked_border = border[:q_border]
        picked_zero = zero_ordered[:q_zero]
        picked = picked_hard + picked_border + picked_zero

        if len(picked) < quota:
            used = {r["id"] for r in picked}
            remainder = [r for r in (hard + border + zero_ordered) if r["id"] not in used]
            picked.extend(remainder[: quota - len(picked)])

        rng.shuffle(picked)
        (out_dir / f"{lang}.json").write_text(
            json.dumps(picked, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        nh = sum(1 for r in picked if r["bucket"] == "hard_trigger")
        nb = sum(1 for r in picked if r["bucket"] == "borderline")
        nz = sum(1 for r in picked if r["bucket"] == "zero_or_prose")
        summary.append(
            {
                "lang": lang,
                "scanned": scanned,
                "poolCounts": {"hard": len(hard), "border": len(border), "zero": len(zero)},
                "picked": len(picked),
                "pickedCounts": {"hard": nh, "border": nb, "zero": nz},
            }
        )
        print(
            f"| `{lang}` | {scanned} | {len(hard)} | {len(border)} | {len(zero)} | "
            f"{len(picked)} | {nh} | {nb} | {nz} |"
        )

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    total_picked = sum(r["picked"] for r in summary)
    print(f"\nTotal sentences selected for v4 Sonnet labelling: {total_picked}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
