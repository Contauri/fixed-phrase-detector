"""Expand val splits (+150 each on 6 sets) and mine active-10.5k using Student v2 on MPS."""

from __future__ import annotations

import json
import random
import re
import time
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from model import PrunedMmBertMwe
from train_v2 import EncodedExample, MweDataset, collate_batch, encode_words

MWE_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = MWE_ROOT / "data"
POOL_DIR = DATA_DIR / "pool"
EVAL_DIR = DATA_DIR / "eval"
PARSEME_TRAIN_DIR = DATA_DIR / "parseme-train"
PILOT_PATH = DATA_DIR / "pilot" / "pilot-12k-labelled.jsonl"
ACTIVE_V1_PATH = DATA_DIR / "active" / "active-8k-labelled.jsonl"
ACTIVE_V2_PATH = DATA_DIR / "active" / "active-24k-labelled.jsonl"
ACTIVE_DIR = DATA_DIR / "active"
CKPT_PATH = MWE_ROOT / "checkpoints" / "v2" / "best.pt"
THRESH_PATH = MWE_ROOT / "checkpoints" / "v2" / "thresholds-v2.json"

VAL_EXPAND_TARGETS = [
    ("es", "es"),
    ("ca", "ca"),
    ("it", "it"),
    ("pt_teacher", "pt"),
    ("nl_teacher", "nl"),
    ("en_teacher", "en"),
]
VAL_EXPAND_COUNTS = (("natural", 75), ("enriched", 53), ("hard_neg", 22))  # sum = 150

# Total: 10,500 rows focused on Romance + tightest calibration sets.
QUOTAS = {
    "es": 2500,
    "pt": 2100,
    "it": 1700,
    "ca": 1500,
    "nl": 1000,
    "en": 900,
    "fr": 400,
    "sv": 400,
}
LANG_ORDER = ["es", "pt", "it", "ca", "nl", "en", "fr", "sv"]

TOKEN_RE = re.compile(r"[^\W\d_]+(?:[·'\u2019-][^\W\d_]+)*|\d+(?:[.,:/-]\d+)*|[^\s\w]", re.UNICODE)
WORD_CHAR_RE = re.compile(r"\w", re.UNICODE)
SEED = 9673


def tokenize_surface(text: str) -> list[dict]:
    tokens = []
    idx = 1
    for m in TOKEN_RE.finditer(text or ""):
        form = m.group(0)
        tokens.append({"id": idx, "form": form, "isPunct": not bool(WORD_CHAR_RE.search(form))})
        idx += 1
    return tokens


def norm_word(w: str) -> str:
    return re.sub(
        r"^[^\w']+|[^\w']+$", "", (w or "").lower().replace("\u2019", "'").replace("\u2018", "'")
    ).strip()


def five_grams(tokens: list[dict]) -> set[str]:
    words = [norm_word(t["form"]) for t in tokens if not t["isPunct"]]
    words = [w for w in words if w]
    if len(words) < 5:
        return set()
    return {" ".join(words[i : i + 5]) for i in range(len(words) - 4)}


def load_exclusions() -> tuple[set[str], set[str], set[str]]:
    excl_hashes: set[str] = set()
    train_ngrams: set[str] = set()
    eval_ngrams: set[str] = set()

    for labelled_path in (PILOT_PATH, ACTIVE_V1_PATH, ACTIVE_V2_PATH):
        with labelled_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                excl_hashes.add(r["hash"])
                toks = r.get("tokens") or tokenize_surface(r.get("text", ""))
                train_ngrams.update(five_grams(toks))

    for pfile in sorted(PARSEME_TRAIN_DIR.glob("*.json")):
        data = json.loads(pfile.read_text(encoding="utf-8"))
        for s in data.get("sentences", []):
            if "hash" in s:
                excl_hashes.add(s["hash"])
            toks = s.get("tokens") or tokenize_surface(s.get("text", ""))
            train_ngrams.update(five_grams(toks))

    for efile in sorted(EVAL_DIR.glob("*.json")):
        data = json.loads(efile.read_text(encoding="utf-8"))
        for split in ("val", "test"):
            for s in data.get(split, []):
                if "hash" in s:
                    excl_hashes.add(s["hash"])
                toks = s.get("tokens") or tokenize_surface(s.get("text", ""))
                eval_ngrams.update(five_grams(toks))

    return excl_hashes, train_ngrams, eval_ngrams


def is_leaked(text: str, h: str, hashes: set[str], ngrams: set[str]) -> bool:
    if h in hashes:
        return True
    toks = tokenize_surface(text)
    sigs = five_grams(toks)
    return any(s in ngrams for s in sigs)


def expand_val_splits(
    excl_hashes: set[str],
    train_ngrams: set[str],
    eval_ngrams: set[str],
    rng: random.Random,
) -> list[dict]:
    all_val_excl_ngrams = set(train_ngrams) | set(eval_ngrams)
    expanded: list[dict] = []

    for eval_name, lang in VAL_EXPAND_TARGETS:
        pool_path = POOL_DIR / f"{lang}.jsonl"
        with pool_path.open("r", encoding="utf-8") as f:
            pool_rows = [json.loads(line) for line in f if line.strip()]

        clean = [
            r for r in pool_rows if not is_leaked(r["text"], r["hash"], excl_hashes, all_val_excl_ngrams)
        ]
        by_bucket = {
            "natural": [r for r in clean if r["bucket"] == "natural"],
            "enriched": [r for r in clean if r["bucket"] == "enriched"],
            "hard_neg": [r for r in clean if r["bucket"] == "hard_neg"],
        }
        for b in by_bucket.values():
            rng.shuffle(b)

        picked: list[dict] = []
        used_local: set[str] = set()
        for bucket, count in VAL_EXPAND_COUNTS:
            taken = 0
            for r in by_bucket[bucket]:
                if taken >= count:
                    break
                if r["hash"] in used_local or is_leaked(r["text"], r["hash"], excl_hashes, all_val_excl_ngrams):
                    continue
                used_local.add(r["hash"])
                toks = tokenize_surface(r["text"])
                sigs = five_grams(toks)
                excl_hashes.add(r["hash"])
                eval_ngrams.update(sigs)
                all_val_excl_ngrams.update(sigs)
                picked.append((r, toks))
                taken += 1
            assert taken == count, f"Only found {taken}/{count} clean {bucket} rows for {eval_name}"

        rng.shuffle(picked)
        for i, (r, toks) in enumerate(picked):
            expanded.append(
                {
                    "id": f"eval_{eval_name}_val_{100 + i:03d}",
                    "evalFile": eval_name,
                    "split": "val",
                    "lang": lang,
                    "text": r["text"],
                    "tokens": toks,
                    "bucket": r["bucket"],
                    "source": r["source"],
                    "license": r["license"],
                    "hash": r["hash"],
                }
            )
        bc = Counter(r["bucket"] for r, _ in picked)
        print(f"  [val_expand] {eval_name:10s}: +{len(picked)} rows {dict(bc)}", flush=True)

    out_path = EVAL_DIR / "val_expand_v3.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for row in expanded:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {out_path}: {len(expanded)} rows", flush=True)
    return expanded


@torch.no_grad()
def score_rows(
    model: PrunedMmBertMwe,
    tokenizer,
    rows: list[dict],
    pad_id: int,
    device: torch.device,
    t_tok: float,
    t_pair: float,
    batch_size: int = 64,
) -> list[tuple[float, float]]:
    encoded: list[EncodedExample] = []
    valid_indices: list[int] = []
    for idx, r in enumerate(rows):
        toks = tokenize_surface(r["text"])
        words = [t["form"] for t in toks]
        tids = [t["id"] for t in toks]
        input_ids, spans, kept_tids = encode_words(tokenizer, words, tids)
        if not spans:
            continue
        encoded.append(
            EncodedExample(
                lang=r["lang"],
                input_ids=input_ids,
                word_spans=spans,
                token_ids=kept_tids,
                fixed_phrases=[],
                names=[],
                masked_phrases=[],
                has_name_labels=False,
                neg_weight=1.0,
                gold_spans=[],
                gold_disc=[],
            )
        )
        valid_indices.append(idx)

    results: list[tuple[float, float]] = [(0.0, 0.0)] * len(rows)
    loader = DataLoader(
        MweDataset(encoded),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_batch(b, pad_id),
    )

    cursor = 0
    for batch in loader:
        tok_logits, pair_logits = model(
            batch["input_ids"].to(device),
            batch["attention_mask"].to(device),
            batch["word_pool"].to(device),
        )
        tok_p = torch.sigmoid(tok_logits[:, :, 0] / t_tok)
        pair_p = torch.sigmoid(pair_logits / t_pair)

        for b_idx, ex in enumerate(batch["examples"]):
            w_len = len(ex.word_spans)
            orig_i = valid_indices[cursor]
            cursor += 1
            if w_len < 2:
                continue
            tp = tok_p[b_idx, :w_len]
            pp = pair_p[b_idx, :w_len, :w_len]
            triu = torch.triu(
                torch.ones((w_len, w_len), dtype=torch.bool, device=device), diagonal=1
            )
            pp_flat = pp[triu]

            u_tok = float((1.0 - 2.0 * (tp - 0.5).abs()).max().item())
            u_pair = (
                float((1.0 - 2.0 * (pp_flat - 0.5).abs()).max().item())
                if pp_flat.numel()
                else 0.0
            )
            max_uncert = max(u_tok, u_pair)

            max_pair = float(pp_flat.max().item()) if pp_flat.numel() else 0.0
            max_tok = float(tp.max().item())
            max_pos = min(max_pair, max_tok) if pp_flat.numel() else max_tok

            results[orig_i] = (max_uncert, max_pos)
    return results


def interleave_round_robin(by_lang: dict[str, list[dict]]) -> list[dict]:
    out: list[dict] = []
    max_len = max((len(v) for v in by_lang.values()), default=0)
    for i in range(max_len):
        for lang in LANG_ORDER:
            items = by_lang.get(lang, [])
            if i < len(items):
                out.append(items[i])
    return out


def main() -> None:
    rng = random.Random(SEED)
    ACTIVE_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Active-learning v3 miner device: {device}", flush=True)

    excl_hashes, train_ngrams, eval_ngrams = load_exclusions()
    print(
        f"Loaded exclusions: {len(excl_hashes)} hashes, {len(train_ngrams)} train 5-grams, "
        f"{len(eval_ngrams)} eval 5-grams",
        flush=True,
    )

    expand_val_splits(excl_hashes, train_ngrams, eval_ngrams, rng)
    print(
        f"After val expansion: {len(excl_hashes)} hashes, {len(eval_ngrams)} eval 5-grams",
        flush=True,
    )

    ckpt = torch.load(CKPT_PATH, map_location=device)
    thresh = json.loads(THRESH_PATH.read_text(encoding="utf-8"))
    t_tok = float(thresh["t_tok"])
    t_pair = float(thresh["t_pair"])
    print(
        f"Loaded Student v2 checkpoint (epoch {ckpt.get('epoch')}, T_tok={t_tok:.2f}, T_pair={t_pair:.2f})",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(ckpt["model_id"])
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    model = PrunedMmBertMwe(
        model_id=ckpt["model_id"],
        keep_ids=ckpt["keep_ids"],
        unk_orig_id=ckpt["unk_orig_id"],
        attn_impl="sdpa",
        dropout=0.0,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    selected_by_lang: dict[str, list[dict]] = {}
    t_total = time.perf_counter()

    for lang in LANG_ORDER:
        quota = QUOTAS[lang]
        t0 = time.perf_counter()
        pool_path = POOL_DIR / f"{lang}.jsonl"
        with pool_path.open("r", encoding="utf-8") as f:
            pool_rows = [json.loads(line) for line in f if line.strip()]

        eligible = [
            r for r in pool_rows if not is_leaked(r["text"], r["hash"], excl_hashes, eval_ngrams)
        ]
        scores = score_rows(
            model, tokenizer, eligible, pad_id, device, t_tok=t_tok, t_pair=t_pair, batch_size=64
        )

        # Mix: 55% uncertain, 30% high-conf positive, 15% low-prob negative.
        n_unc = int(round(quota * 0.55))
        n_pos = int(round(quota * 0.30))
        n_neg = quota - n_unc - n_pos

        used: set[str] = set()
        chosen: list[dict] = []

        by_unc = sorted(range(len(eligible)), key=lambda i: scores[i][0], reverse=True)
        for i in by_unc:
            if len(chosen) >= n_unc:
                break
            r = eligible[i]
            if r["hash"] in used:
                continue
            used.add(r["hash"])
            chosen.append(
                {
                    **r,
                    "mine_reason": "uncertain",
                    "v2_uncert": round(scores[i][0], 4),
                    "v2_max_pos": round(scores[i][1], 4),
                }
            )

        pos_idxs = [
            i for i in range(len(eligible)) if scores[i][1] >= 0.80 and eligible[i]["hash"] not in used
        ]
        rng.shuffle(pos_idxs)
        pos_idxs.sort(key=lambda i: scores[i][1], reverse=True)
        for i in pos_idxs[:n_pos]:
            r = eligible[i]
            used.add(r["hash"])
            chosen.append(
                {
                    **r,
                    "mine_reason": "high_conf_pos",
                    "v2_uncert": round(scores[i][0], 4),
                    "v2_max_pos": round(scores[i][1], 4),
                }
            )

        neg_idxs = [
            i for i in range(len(eligible)) if scores[i][1] < 0.15 and eligible[i]["hash"] not in used
        ]
        rng.shuffle(neg_idxs)
        for i in neg_idxs[:n_neg]:
            r = eligible[i]
            used.add(r["hash"])
            chosen.append(
                {
                    **r,
                    "mine_reason": "low_prob_neg",
                    "v2_uncert": round(scores[i][0], 4),
                    "v2_max_pos": round(scores[i][1], 4),
                }
            )

        if len(chosen) < quota:
            for i in by_unc:
                if len(chosen) >= quota:
                    break
                r = eligible[i]
                if r["hash"] in used:
                    continue
                used.add(r["hash"])
                chosen.append(
                    {
                        **r,
                        "mine_reason": "uncertain_fill",
                        "v2_uncert": round(scores[i][0], 4),
                        "v2_max_pos": round(scores[i][1], 4),
                    }
                )

        # Strict anti-leakage assertion against all prior hashes and all eval 5-grams (incl. new val).
        for c in chosen:
            assert not is_leaked(
                c["text"], c["hash"], excl_hashes, eval_ngrams
            ), f"Leakage in {lang}: {c['hash']}"

        rng.shuffle(chosen)
        selected_by_lang[lang] = [
            {
                "id": f"act3_{lang}_{idx:04d}",
                "lang": lang,
                "text": c["text"],
                "bucket": c["bucket"],
                "mine_reason": c["mine_reason"],
                "v2_uncert": c["v2_uncert"],
                "v2_max_pos": c["v2_max_pos"],
                "source": c["source"],
                "license": c["license"],
                "hash": c["hash"],
            }
            for idx, c in enumerate(chosen)
        ]

        rc = Counter(c["mine_reason"] for c in chosen)
        print(
            f"  [{lang}] scored {len(eligible):5d} in {time.perf_counter() - t0:5.1f}s | "
            f"selected={len(chosen):4d} {dict(rc)}",
            flush=True,
        )

    interleaved = interleave_round_robin(selected_by_lang)
    out_path = ACTIVE_DIR / "active-10.5k.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for r in interleaved:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"\nWrote {out_path}: {len(interleaved)} round-robin rows in "
        f"{(time.perf_counter() - t_total) / 60:.1f} min",
        flush=True,
    )


if __name__ == "__main__":
    main()
