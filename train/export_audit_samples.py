"""Export 30 unseen natural-text INT8 highlights per language for human precision audit."""

from __future__ import annotations

import json
import random
import re
import time
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer
from ai_edge_litert.interpreter import Interpreter

from model import decode_fixed_phrases
from train_v3 import APP_LANGUAGES, encode_words

MWE_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = MWE_ROOT / "data"
POOL_DIR = DATA_DIR / "pool"
EVAL_DIR = DATA_DIR / "eval"
PARSEME_TRAIN_DIR = DATA_DIR / "parseme-train"
CKPT_DIR = MWE_ROOT / "checkpoints" / "ship"
TOK_DIR = MWE_ROOT / "checkpoints" / "v3" / "tokenizer"
INT8_TFLITE_PATH = CKPT_DIR / "mwe_student_int8.tflite"
INT8_THRESH_PATH = CKPT_DIR / "thresholds.json"
REPORT_PATH = MWE_ROOT / "reports" / "step5-human-audit-samples.md"

EXCL_JSONL = [
    DATA_DIR / "pilot" / "pilot-12k-labelled.jsonl",
    DATA_DIR / "active" / "active-8k-labelled.jsonl",
    DATA_DIR / "active" / "active-24k-labelled.jsonl",
    DATA_DIR / "active" / "active-10.5k-labelled.jsonl",
]

SEQ_LEN = 80
MAX_WORDS = 48
TARGET_HIGHLIGHTS = 30
MAX_SCAN = 1200
SEED = 9673

TOKEN_RE = re.compile(r"[^\W\d_]+(?:[·'\u2019-][^\W\d_]+)*|\d+(?:[.,:/-]\d+)*|[^\s\w]", re.UNICODE)
WORD_CHAR_RE = re.compile(r"\w", re.UNICODE)

THRESH_KEY = {
    "en": "en_teacher",
    "pt": "pt_teacher",
    "nl": "nl_teacher",
}


def tokenize_surface(text: str) -> list[dict]:
    tokens = []
    idx = 1
    for m in TOKEN_RE.finditer(text or ""):
        form = m.group(0)
        tokens.append({"id": idx, "form": form, "isPunct": not bool(WORD_CHAR_RE.search(form))})
        idx += 1
    return tokens


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def load_excluded_hashes() -> set[str]:
    excl: set[str] = set()
    for p in EXCL_JSONL:
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    excl.add(json.loads(line)["hash"])
    for pfile in sorted(PARSEME_TRAIN_DIR.glob("*.json")):
        data = json.loads(pfile.read_text(encoding="utf-8"))
        for s in data.get("sentences", []):
            if "hash" in s:
                excl.add(s["hash"])
    for efile in sorted(EVAL_DIR.glob("*.json")):
        data = json.loads(efile.read_text(encoding="utf-8"))
        for split in ("val", "test"):
            for s in data.get(split, []):
                if "hash" in s:
                    excl.add(s["hash"])
    return excl


def render_bold_sentence(text: str, spans: list[tuple[int, int]], highlight_ids: set[int], tids: list[int]) -> str:
    # Build character spans directly from regex matches so original spacing and punctuation stay intact.
    matches = list(TOKEN_RE.finditer(text or ""))
    id_to_match = {i + 1: m for i, m in enumerate(matches)}
    out: list[str] = []
    cursor = 0
    for tid in sorted(highlight_ids):
        m = id_to_match.get(tid)
        if m is None or m.start() < cursor:
            continue
        out.append(text[cursor : m.start()])
        out.append(f"**{m.group(0)}**")
        cursor = m.end()
    out.append(text[cursor:])
    return "".join(out)


def main() -> None:
    rng = random.Random(SEED)
    thresh = json.loads(INT8_THRESH_PATH.read_text(encoding="utf-8"))
    t_tok = float(thresh["t_tok"])
    t_pair = float(thresh["t_pair"])

    winner_name = thresh.get("winner", "unknown")
    tokenizer = AutoTokenizer.from_pretrained(str(TOK_DIR))
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    excl_hashes = load_excluded_hashes()
    print(f"Loaded {len(excl_hashes)} excluded hashes for audit sampling", flush=True)

    interp = Interpreter(model_path=str(INT8_TFLITE_PATH), num_threads=8)
    interp.allocate_tensors()
    in_details = interp.get_input_details()
    out_details = interp.get_output_details()

    summary_rows = []
    sections = []

    for lang in APP_LANGUAGES:
        t_key = THRESH_KEY.get(lang, lang)
        hp_tt, hp_pt = thresh["per_lang"][t_key]["hp"]

        pool_path = POOL_DIR / f"{lang}.jsonl"
        with pool_path.open("r", encoding="utf-8") as f:
            natural = [
                r
                for r in (json.loads(line) for line in f if line.strip())
                if r.get("bucket") == "natural" and r["hash"] not in excl_hashes
            ]
        rng.shuffle(natural)

        scanned = 0
        hits: list[dict] = []
        disc_count = 0

        for r in natural:
            if len(hits) >= TARGET_HIGHLIGHTS or scanned >= MAX_SCAN:
                break
            toks = tokenize_surface(r["text"])
            words = [t["form"] for t in toks]
            tids = [t["id"] for t in toks]
            input_ids, spans, kept_tids = encode_words(tokenizer, words, tids, max_seq_len=SEQ_LEN)
            if not spans or len(spans) > MAX_WORDS:
                continue

            scanned += 1
            ids_arr = np.full((1, SEQ_LEN), pad_id, dtype=np.int64)
            mask_arr = np.zeros((1, SEQ_LEN), dtype=np.int64)
            pool_arr = np.zeros((1, MAX_WORDS, SEQ_LEN), dtype=np.float32)
            ids_arr[0, : len(input_ids)] = input_ids
            mask_arr[0, : len(input_ids)] = 1
            for pos, (st, en) in enumerate(spans):
                pool_arr[0, pos, st:en] = 1.0 / max(1, en - st)

            for d in in_details:
                sh = tuple(d["shape"].tolist())
                if sh == (1, MAX_WORDS, SEQ_LEN):
                    interp.set_tensor(d["index"], pool_arr.astype(d["dtype"]))
                elif "mask" in d["name"].lower():
                    interp.set_tensor(d["index"], mask_arr.astype(d["dtype"]))
                else:
                    interp.set_tensor(d["index"], ids_arr.astype(d["dtype"]))
            interp.invoke()
            out_tensors = [interp.get_tensor(d["index"]) for d in out_details]
            lt_tok = next(t for t in out_tensors if t.shape[-1] == 2)
            lt_pair = next(t for t in out_tensors if t.shape[-1] == MAX_WORDS)
            w = len(spans)
            tp = sigmoid(lt_tok[0, :w, 0] / t_tok).tolist()
            pp = sigmoid(lt_pair[0, :w, :w] / t_pair).tolist()
            preds = decode_fixed_phrases(tp, pp, kept_tids, hp_tt, hp_pt)
            if not preds:
                continue

            tid_to_pos = {tid: pos for pos, tid in enumerate(kept_tids)}
            id_to_form = {t["id"]: t["form"] for t in toks}
            for p in preds:
                if len(hits) >= TARGET_HIGHLIGHTS:
                    break
                is_disc = p[-1] - p[0] + 1 > len(p)
                if is_disc:
                    disc_count += 1
                idxs = [tid_to_pos[tid] for tid in p]
                mean_tok = sum(tp[i] for i in idxs) / len(idxs)
                pair_vals = [pp[idxs[a]][idxs[b]] for a in range(len(idxs)) for b in range(a + 1, len(idxs))]
                mean_pair = sum(pair_vals) / max(1, len(pair_vals))
                phrase = " ".join(id_to_form[tid] for tid in p)
                rendered = render_bold_sentence(r["text"], spans, set(p), kept_tids)
                hits.append(
                    {
                        "phrase": phrase,
                        "kind": "discontinuous" if is_disc else "contiguous",
                        "mean_tok": mean_tok,
                        "mean_pair": mean_pair,
                        "rendered": rendered,
                    }
                )

        rate = (len(hits) / scanned * 100.0) if scanned else 0.0
        disc_pct = (disc_count / len(hits) * 100.0) if hits else 0.0
        summary_rows.append((lang, t_key, hp_tt, hp_pt, scanned, len(hits), rate, disc_pct))
        print(
            f"  [{lang}] ({t_key} {hp_tt:.3f},{hp_pt:.3f}) scanned={scanned:4d} hits={len(hits):2d} "
            f"rate={rate:4.1f} per 100 | disc={disc_pct:4.1f}%",
            flush=True,
        )

        sec = [
            f"## `{lang}` (thresholds from `{t_key}`: tok `{hp_tt:.3f}`, pair `{hp_pt:.3f}`)",
            "",
            f"- Highlights collected: {len(hits)} from {scanned} unseen natural sentences ({rate:.1f} per 100 sentences, {disc_pct:.1f}% discontinuous)",
            "",
            "| # | Phrase | Kind | Tok score | Pair score | Sentence |",
            "| ---: | --- | --- | ---: | ---: | --- |",
        ]
        for idx, h in enumerate(hits, start=1):
            clean_sent = h["rendered"].replace("|", "\\|").replace("\n", " ")
            clean_ph = h["phrase"].replace("|", "\\|")
            sec.append(
                f"| {idx} | `{clean_ph}` | {h['kind']} | {h['mean_tok']:.3f} | {h['mean_pair']:.3f} | {clean_sent} |"
            )
        sec.append("")
        sections.extend(sec)

    lines = [
        f"# Step 5 human audit samples (winning model `{winner_name}` INT8, unseen natural text)",
        "",
        f"- Date: {time.strftime('%Y-%m-%d')}",
        f"- Model: `ml/mwe/checkpoints/ship/mwe_student_int8.tflite` (winner `{winner_name}`, `SEQ_LEN=80`, `MAX_WORDS=48`)",
        "- Source: unseen `bucket == \"natural\"` pool sentences strictly excluding all training files, PARSEME train, and all frozen eval sets",
        "- Operating point: direct INT8 high-precision thresholds (`en`, `pt`, and `nl` use `en_teacher`, `pt_teacher`, and `nl_teacher`)",
        "",
        "## Summary",
        "",
        "| Lang | Threshold key | HP thresholds (tok, pair) | Scanned | Highlights | Rate per 100 | Discontinuous |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for lang, t_key, hp_tt, hp_pt, scanned, n_hits, rate, disc_pct in summary_rows:
        lines.append(
            f"| `{lang}` | `{t_key}` | ({hp_tt:.3f}, {hp_pt:.3f}) | {scanned} | {n_hits} | {rate:.1f} | {disc_pct:.1f}% |"
        )
    lines.append("")
    lines.extend(sections)

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
