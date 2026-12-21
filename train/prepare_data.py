"""Prepare Student v0 training JSONL and 12-language pruned tokenizer vocabulary."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

MWE_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = MWE_ROOT / "data"
PILOT_PATH = DATA_DIR / "pilot" / "pilot-12k-labelled.jsonl"
PARSEME_TRAIN_DIR = DATA_DIR / "parseme-train"
POOL_DIR = DATA_DIR / "pool"
EVAL_DIR = DATA_DIR / "eval"
TRAIN_OUT_DIR = DATA_DIR / "train"
CKPT_DIR = MWE_ROOT / "checkpoints" / "v0"

MODEL_ID = "jhu-clsp/mmBERT-small"


def build_train_rows() -> list[dict]:
    rows: list[dict] = []

    with PILOT_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            fixed_phrases = []
            names = []
            for p in r.get("phrases", []):
                toks = [int(x) for x in p["tokens"]]
                if len(toks) < 2:
                    continue
                if p.get("type") == "name":
                    names.append({"tokens": toks, "weight": 1.0 if p.get("votes", 2) >= 3 else 0.65})
                else:
                    fixed_phrases.append(
                        {
                            "tokens": toks,
                            "type": p.get("type", "set"),
                            "weight": 1.0 if p.get("votes", 2) >= 3 else 0.65,
                            "votes": int(p.get("votes", 2)),
                        }
                    )
            masked_phrases = []
            for p in r.get("singleVotes", []):
                if p.get("type") == "name":
                    continue
                toks = [int(x) for x in p["tokens"]]
                if len(toks) >= 2:
                    masked_phrases.append({"tokens": toks})

            rows.append(
                {
                    "id": r["id"],
                    "lang": r["lang"],
                    "source_kind": "pilot_teacher",
                    "tokens": [t["form"] for t in r["tokens"]],
                    "token_ids": [int(t["id"]) for t in r["tokens"]],
                    "fixed_phrases": fixed_phrases,
                    "names": names,
                    "masked_phrases": masked_phrases,
                    "has_name_labels": True,
                }
            )

    for pfile in sorted(PARSEME_TRAIN_DIR.glob("*.json")):
        data = json.loads(pfile.read_text(encoding="utf-8"))
        lang = data["lang"]
        for idx, s in enumerate(data.get("sentences", [])):
            fixed_phrases = []
            for m in s.get("mwes", []):
                toks = [int(x) for x in m["tokenIds"]]
                if len(toks) >= 2:
                    fixed_phrases.append(
                        {
                            "tokens": toks,
                            "type": m.get("category", "MWE"),
                            "weight": 1.0,
                            "votes": 3,
                        }
                    )
            rows.append(
                {
                    "id": f"parseme_{lang}_{idx:05d}",
                    "lang": lang,
                    "source_kind": "parseme_gold",
                    "tokens": [t["form"] for t in s["tokens"]],
                    "token_ids": [int(t["id"]) for t in s["tokens"]],
                    "fixed_phrases": fixed_phrases,
                    "names": [],
                    "masked_phrases": [],
                    "has_name_labels": False,
                }
            )

    return rows


def build_vocab_keep_ids(tokenizer, train_rows: list[dict]) -> list[int]:
    keep: set[int] = set(tokenizer.all_special_ids)
    # Keep basic control and byte-fallback tokens in the first 256 IDs so rare punctuation never breaks.
    keep.update(range(min(256, len(tokenizer))))

    texts: list[str] = []
    for r in train_rows:
        texts.append(" ".join(r["tokens"]))

    for pfile in sorted(POOL_DIR.glob("*.jsonl")):
        with pfile.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    texts.append(json.loads(line)["text"])

    for efile in sorted(EVAL_DIR.glob("*.json")):
        data = json.loads(efile.read_text(encoding="utf-8"))
        for split in ("val", "test"):
            for s in data.get(split, []):
                texts.append(s["text"])

    batch_size = 2048
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(
            texts[i : i + batch_size],
            add_special_tokens=True,
            truncation=True,
            max_length=128,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        for ids in enc["input_ids"]:
            keep.update(ids)

    return sorted(i for i in keep if 0 <= i < len(tokenizer))


def main() -> None:
    TRAIN_OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    train_rows = build_train_rows()
    out_path = TRAIN_OUT_DIR / "v0-train.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_lang = Counter(r["lang"] for r in train_rows)
    by_kind = Counter(r["source_kind"] for r in train_rows)
    n_fixed = sum(len(r["fixed_phrases"]) for r in train_rows)
    n_masked = sum(len(r["masked_phrases"]) for r in train_rows)
    n_names = sum(len(r["names"]) for r in train_rows)

    print(f"Wrote {out_path}: {len(train_rows)} rows ({dict(by_kind)})")
    print(f"  fixed_phrases={n_fixed}, masked_1of3={n_masked}, names={n_names}")
    print(f"  per_lang={dict(sorted(by_lang.items()))}")

    print(f"Loading tokenizer {MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    keep_ids = build_vocab_keep_ids(tokenizer, train_rows)
    orig_vocab = len(tokenizer)

    vocab_path = CKPT_DIR / "vocab_keep_ids.json"
    vocab_meta = {
        "model_id": MODEL_ID,
        "orig_vocab_size": orig_vocab,
        "pruned_vocab_size": len(keep_ids),
        "keep_ids": keep_ids,
        "unk_token_id": tokenizer.unk_token_id if tokenizer.unk_token_id is not None else 0,
    }
    vocab_path.write_text(json.dumps(vocab_meta), encoding="utf-8")
    print(
        f"Wrote {vocab_path}: pruned vocab {len(keep_ids)} / {orig_vocab} "
        f"({len(keep_ids) / orig_vocab * 100:.1f}%)"
    )


if __name__ == "__main__":
    main()
