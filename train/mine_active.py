"""Mine 13,000 active-learned sentences from the 240k pool using Student v0 on MPS.

Also freezes 200-sentence teacher-consensus eval sets for pt and en (100 val, 100 test each)
strictly disjoint from pilot-12k, PARSEME, and active-13k.
"""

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
from train_v0 import EncodedExample, MweDataset, collate_batch, encode_words

MWE_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = MWE_ROOT / "data"
POOL_DIR = DATA_DIR / "pool"
EVAL_DIR = DATA_DIR / "eval"
PARSEME_TRAIN_DIR = DATA_DIR / "parseme-train"
PILOT_PATH = DATA_DIR / "pilot" / "pilot-12k-labelled.jsonl"
ACTIVE_DIR = DATA_DIR / "active"
CKPT_PATH = MWE_ROOT / "checkpoints" / "v0" / "best.pt"

QUOTAS = {
    # Weak tier (6,400)
    "es": 1600,
    "it": 1600,
    "ca": 1600,
    "nl": 1600,
    # Mid tier (4,000)
    "pt": 1000,
    "de": 1000,
    "en": 1000,
    "fr": 1000,
    # Strong tier (2,600)
    "sv": 650,
    "ru": 650,
    "uk": 650,
    "pl": 650,
}

TOKEN_RE = re.compile(r"[^\W\d_]+(?:[·'\u2019-][^\W\d_]+)*|\d+(?:[.,:/-]\d+)*|[^\s\w]", re.UNICODE)
WORD_CHAR_RE = re.compile(r"\w", re.UNICODE)
SEED = 967


def tokenize_surface(text: str) -> list[dict]:
    tokens = []
    idx = 1
    for m in TOKEN_RE.finditer(text or ""):
        form = m.group(0)
        tokens.append({"id": idx, "form": form, "isPunct": not bool(WORD_CHAR_RE.search(form))})
        idx += 1
    return tokens


def norm_word(w: str) -> str:
    return re.sub(r"^[^\w']+|[^\w']+$", "", (w or "").lower().replace("\u2019", "'").replace("\u2018", "'")).strip()


def five_grams(tokens: list[dict]) -> set[str]:
    words = [norm_word(t["form"]) for t in tokens if not t["isPunct"]]
    words = [w for w in words if w]
    if len(words) < 5:
        return set()
    return {" ".join(words[i : i + 5]) for i in range(len(words) - 4)}


def load_exclusions() -> tuple[set[str], set[str]]:
    excl_hashes: set[str] = set()
    eval_ngrams: set[str] = set()

    with PILOT_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                excl_hashes.add(json.loads(line)["hash"])

    for pfile in sorted(PARSEME_TRAIN_DIR.glob("*.json")):
        data = json.loads(pfile.read_text(encoding="utf-8"))
        for s in data.get("sentences", []):
            if "hash" in s:
                excl_hashes.add(s["hash"])

    for efile in sorted(EVAL_DIR.glob("*.json")):
        if efile.name in {"pt_teacher.json", "en_teacher.json"}:
            continue
        data = json.loads(efile.read_text(encoding="utf-8"))
        for split in ("val", "test"):
            for s in data.get(split, []):
                if "hash" in s:
                    excl_hashes.add(s["hash"])
                toks = s.get("tokens") or tokenize_surface(s.get("text", ""))
                eval_ngrams.update(five_grams(toks))

    return excl_hashes, eval_ngrams


def is_leaked(text: str, h: str, excl_hashes: set[str], eval_ngrams: set[str]) -> bool:
    if h in excl_hashes:
        return True
    toks = tokenize_surface(text)
    sigs = five_grams(toks)
    return any(s in eval_ngrams for s in sigs)


def freeze_teacher_eval(
    lang: str,
    pool_rows: list[dict],
    excl_hashes: set[str],
    eval_ngrams: set[str],
    rng: random.Random,
) -> list[dict]:
    out_path = EVAL_DIR / f"{lang}_teacher.json"
    if out_path.exists():
        data = json.loads(out_path.read_text(encoding="utf-8"))
        for split in ("val", "test"):
            for s in data.get(split, []):
                excl_hashes.add(s["hash"])
                eval_ngrams.update(five_grams(s.get("tokens") or tokenize_surface(s["text"])))
        print(f"  [reused] {out_path} (val={len(data['val'])}, test={len(data['test'])})")
        return data["val"] + data["test"]

    clean = [r for r in pool_rows if not is_leaked(r["text"], r["hash"], excl_hashes, eval_ngrams)]
    by_bucket = {
        "natural": [r for r in clean if r["bucket"] == "natural"],
        "enriched": [r for r in clean if r["bucket"] == "enriched"],
        "hard_neg": [r for r in clean if r["bucket"] == "hard_neg"],
    }
    for b in by_bucket.values():
        rng.shuffle(b)

    picked: list[dict] = []
    for b, count in (("natural", 100), ("enriched", 70), ("hard_neg", 30)):
        picked.extend(by_bucket[b][:count])
    rng.shuffle(picked)

    val_rows = []
    test_rows = []
    for idx, r in enumerate(picked):
        toks = tokenize_surface(r["text"])
        excl_hashes.add(r["hash"])
        eval_ngrams.update(five_grams(toks))
        rec = {
            "id": f"{lang}_teacher_{'val' if idx < 100 else 'test'}_{idx % 100:03d}",
            "lang": lang,
            "text": r["text"],
            "tokens": toks,
            "bucket": r["bucket"],
            "source": r["source"],
            "license": r["license"],
            "hash": r["hash"],
        }
        if idx < 100:
            val_rows.append(rec)
        else:
            test_rows.append(rec)

    payload = {
        "lang": lang,
        "evalType": "stratified_unlabelled",
        "frozenAt": time.strftime("%Y-%m-%d"),
        "valCount": len(val_rows),
        "testCount": len(test_rows),
        "val": val_rows,
        "test": test_rows,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  [froze] {out_path} (val={len(val_rows)}, test={len(test_rows)})")
    return val_rows + test_rows


@torch.no_grad()
def score_rows(
    model: PrunedMmBertMwe,
    tokenizer,
    rows: list[dict],
    pad_id: int,
    device: torch.device,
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
        tok_p = torch.sigmoid(tok_logits[:, :, 0])  # [B, W]
        pair_p = torch.sigmoid(pair_logits)  # [B, W, W]

        for b_idx, ex in enumerate(batch["examples"]):
            w_len = len(ex.word_spans)
            orig_i = valid_indices[cursor]
            cursor += 1
            if w_len < 2:
                continue
            tp = tok_p[b_idx, :w_len]
            pp = pair_p[b_idx, :w_len, :w_len]
            triu = torch.triu(torch.ones((w_len, w_len), dtype=torch.bool, device=device), diagonal=1)
            pp_flat = pp[triu]

            # Decision-boundary uncertainty across both token and pair predictions.
            u_tok = float((1.0 - 2.0 * (tp - 0.5).abs()).max().item())
            u_pair = float((1.0 - 2.0 * (pp_flat - 0.5).abs()).max().item()) if pp_flat.numel() else 0.0
            max_uncert = max(u_tok, u_pair)

            # Highest predicted positive probability (pair score gated loosely by token score).
            max_pair = float(pp_flat.max().item()) if pp_flat.numel() else 0.0
            max_tok = float(tp.max().item())
            max_pos = min(max_pair, max_tok) if pp_flat.numel() else max_tok

            results[orig_i] = (max_uncert, max_pos)
    return results


def main() -> None:
    rng = random.Random(SEED)
    ACTIVE_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Active-learning miner device: {device}")

    ckpt = torch.load(CKPT_PATH, map_location=device)
    tokenizer = AutoTokenizer.from_pretrained(ckpt["model_id"])
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    model = PrunedMmBertMwe(
        model_id=ckpt["model_id"],
        keep_ids=ckpt["keep_ids"],
        unk_orig_id=ckpt["unk_orig_id"],
        attn_impl="sdpa",
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    excl_hashes, eval_ngrams = load_exclusions()
    print(f"Loaded exclusions: {len(excl_hashes)} hashes, {len(eval_ngrams)} eval 5-grams")

    all_selected: list[dict] = []
    t_total = time.perf_counter()

    for lang, quota in QUOTAS.items():
        t0 = time.perf_counter()
        pool_path = POOL_DIR / f"{lang}.jsonl"
        with pool_path.open("r", encoding="utf-8") as f:
            pool_rows = [json.loads(line) for line in f if line.strip()]

        if lang in {"pt", "en"}:
            freeze_teacher_eval(lang, pool_rows, excl_hashes, eval_ngrams, rng)

        eligible = [r for r in pool_rows if not is_leaked(r["text"], r["hash"], excl_hashes, eval_ngrams)]
        scores = score_rows(model, tokenizer, eligible, pad_id, device, batch_size=64)

        n_unc = int(round(quota * 0.60))
        n_pos = int(round(quota * 0.25))
        n_neg = quota - n_unc - n_pos

        used: set[str] = set()
        chosen: list[dict] = []

        # 1. 60% highest-uncertainty boundary cases.
        by_unc = sorted(range(len(eligible)), key=lambda i: scores[i][0], reverse=True)
        for i in by_unc:
            if sum(1 for c in chosen if c["mine_reason"] == "uncertain") >= n_unc:
                break
            r = eligible[i]
            if r["hash"] in used:
                continue
            used.add(r["hash"])
            chosen.append(
                {
                    **r,
                    "mine_reason": "uncertain",
                    "v0_uncert": round(scores[i][0], 4),
                    "v0_max_pos": round(scores[i][1], 4),
                }
            )

        # 2. 25% high-confidence predicted positives (catch systematic false positives).
        pos_idxs = [i for i in range(len(eligible)) if scores[i][1] >= 0.80 and eligible[i]["hash"] not in used]
        rng.shuffle(pos_idxs)
        pos_idxs.sort(key=lambda i: scores[i][1], reverse=True)
        for i in pos_idxs[:n_pos]:
            r = eligible[i]
            used.add(r["hash"])
            chosen.append(
                {
                    **r,
                    "mine_reason": "high_conf_pos",
                    "v0_uncert": round(scores[i][0], 4),
                    "v0_max_pos": round(scores[i][1], 4),
                }
            )

        # 3. 15% low-probability natural negatives.
        neg_idxs = [i for i in range(len(eligible)) if scores[i][1] < 0.15 and eligible[i]["hash"] not in used]
        rng.shuffle(neg_idxs)
        for i in neg_idxs[:n_neg]:
            r = eligible[i]
            used.add(r["hash"])
            chosen.append(
                {
                    **r,
                    "mine_reason": "low_prob_neg",
                    "v0_uncert": round(scores[i][0], 4),
                    "v0_max_pos": round(scores[i][1], 4),
                }
            )

        # Fill any shortfall from remaining highest-uncertainty items.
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
                        "v0_uncert": round(scores[i][0], 4),
                        "v0_max_pos": round(scores[i][1], 4),
                    }
                )

        # Final strict anti-leakage assertion per selected row.
        for c in chosen:
            assert not is_leaked(c["text"], c["hash"], excl_hashes, eval_ngrams), f"Leakage in {lang}: {c['hash']}"

        for idx, c in enumerate(chosen):
            all_selected.append(
                {
                    "id": f"act_{lang}_{idx:04d}",
                    "lang": lang,
                    "text": c["text"],
                    "bucket": c["bucket"],
                    "mine_reason": c["mine_reason"],
                    "v0_uncert": c["v0_uncert"],
                    "v0_max_pos": c["v0_max_pos"],
                    "source": c["source"],
                    "license": c["license"],
                    "hash": c["hash"],
                }
            )

        rc = Counter(c["mine_reason"] for c in chosen)
        print(
            f"  [{lang}] scored {len(eligible):5d} in {time.perf_counter() - t0:5.1f}s | "
            f"selected={len(chosen):4d} {dict(rc)}"
        )

    out_path = ACTIVE_DIR / "active-13k.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for r in all_selected:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"\nWrote {out_path}: {len(all_selected)} rows in {(time.perf_counter() - t_total) / 60:.1f} min"
    )


if __name__ == "__main__":
    main()
