"""Prepare Student v3 training data (pilot + active-8k + active-24k + active-10.5k + PARSEME), vocab, and local tokenizer."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

MWE_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = MWE_ROOT / "data"
PILOT_PATH = DATA_DIR / "pilot" / "pilot-12k-labelled.jsonl"
ACTIVE_V1_PATH = DATA_DIR / "active" / "active-8k-labelled.jsonl"
ACTIVE_V2_PATH = DATA_DIR / "active" / "active-24k-labelled.jsonl"
ACTIVE_V3_PATH = DATA_DIR / "active" / "active-10.5k-labelled.jsonl"
PARSEME_TRAIN_DIR = DATA_DIR / "parseme-train"
POOL_DIR = DATA_DIR / "pool"
EVAL_DIR = DATA_DIR / "eval"
TRAIN_OUT_DIR = DATA_DIR / "train"
CKPT_DIR = MWE_ROOT / "checkpoints" / "v3"
TOK_OUT_DIR = CKPT_DIR / "tokenizer"

MODEL_ID = "jhu-clsp/mmBERT-small"


def load_teacher_jsonl(path: Path, source_kind: str) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            fixed_phrases = []
            names = []
            ran_ds = bool(r.get("ranDeepseek", True))
            for p in r.get("phrases", []):
                toks = [int(x) for x in p["tokens"]]
                if len(toks) < 2:
                    continue
                votes = int(p.get("votes", 2))
                if votes >= 3:
                    weight = 1.0
                elif not ran_ds:
                    # Alibaba ∩ Mistral unanimous agreement in cascade-strict mode.
                    weight = 0.85
                else:
                    weight = 0.65
                if p.get("type") == "name":
                    names.append({"tokens": toks, "weight": weight})
                else:
                    fixed_phrases.append(
                        {
                            "tokens": toks,
                            "type": p.get("type", "set"),
                            "weight": weight,
                            "votes": votes,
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
                    "source_kind": source_kind,
                    "tokens": [t["form"] for t in r["tokens"]],
                    "token_ids": [int(t["id"]) for t in r["tokens"]],
                    "fixed_phrases": fixed_phrases,
                    "names": names,
                    "masked_phrases": masked_phrases,
                    "has_name_labels": True,
                    "neg_weight": 1.0,
                }
            )
    return rows


def build_train_rows() -> list[dict]:
    rows = load_teacher_jsonl(PILOT_PATH, "pilot_teacher")
    rows.extend(load_teacher_jsonl(ACTIVE_V1_PATH, "active_v1_teacher"))
    rows.extend(load_teacher_jsonl(ACTIVE_V2_PATH, "active_v2_teacher"))
    rows.extend(load_teacher_jsonl(ACTIVE_V3_PATH, "active_v3_teacher"))

    for pfile in sorted(PARSEME_TRAIN_DIR.glob("*.json")):
        data = json.loads(pfile.read_text(encoding="utf-8"))
        lang = data["lang"]
        neg_weight = 0.25 if lang == "en" else 1.0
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
                    "neg_weight": neg_weight,
                }
            )

    return rows


def build_vocab(tokenizer, train_rows: list[dict], min_freq: int = 1) -> tuple[list[int], float]:
    freq: Counter[int] = Counter()
    texts: list[str] = [" ".join(r["tokens"]) for r in train_rows]

    for pfile in sorted(POOL_DIR.glob("*.jsonl")):
        with pfile.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    texts.append(json.loads(line)["text"])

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
            freq.update(ids)

    keep: set[int] = set(tokenizer.all_special_ids)
    keep.update(range(min(256, len(tokenizer))))
    for tid, count in freq.items():
        if count >= min_freq:
            keep.add(tid)

    # Measure OOV rate on frozen val splits (never used to build the vocab).
    val_total = 0
    val_oov = 0
    val_texts: list[str] = []
    for efile in sorted(EVAL_DIR.glob("*.json")):
        data = json.loads(efile.read_text(encoding="utf-8"))
        for s in data.get("val", []):
            val_texts.append(s["text"])

    for i in range(0, len(val_texts), batch_size):
        enc = tokenizer(
            val_texts[i : i + batch_size],
            add_special_tokens=False,
            truncation=True,
            max_length=128,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        for ids in enc["input_ids"]:
            for tid in ids:
                val_total += 1
                if tid not in keep:
                    val_oov += 1

    oov_rate = val_oov / max(1, val_total)
    return sorted(i for i in keep if 0 <= i < len(tokenizer)), oov_rate


def main() -> None:
    TRAIN_OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    TOK_OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_rows = build_train_rows()
    out_path = TRAIN_OUT_DIR / "v3-train.jsonl"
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

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.save_pretrained(str(TOK_OUT_DIR))
    print(f"Saved local tokenizer to {TOK_OUT_DIR}")

    min_freq = 1
    keep_ids, oov_rate = build_vocab(tokenizer, train_rows, min_freq=min_freq)

    orig_vocab = len(tokenizer)
    vocab_path = CKPT_DIR / "vocab_keep_ids.json"
    vocab_meta = {
        "model_id": MODEL_ID,
        "min_freq": min_freq,
        "val_oov_rate": oov_rate,
        "orig_vocab_size": orig_vocab,
        "pruned_vocab_size": len(keep_ids),
        "keep_ids": keep_ids,
        "unk_token_id": tokenizer.unk_token_id if tokenizer.unk_token_id is not None else 0,
    }
    vocab_path.write_text(json.dumps(vocab_meta), encoding="utf-8")
    print(
        f"Wrote {vocab_path}: min_freq={min_freq}, pruned vocab {len(keep_ids)} / {orig_vocab} "
        f"({len(keep_ids) / orig_vocab * 100:.1f}%), val OOV={oov_rate * 100:.3f}%"
    )


if __name__ == "__main__":
    main()
