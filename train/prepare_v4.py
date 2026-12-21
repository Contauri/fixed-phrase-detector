"""Prepare Student v4 training data (Stage A: v3 + 2x Sonnet book; Stage B: polish), vocab, and tokenizer."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_ID = "jhu-clsp/mmBERT-small"


def load_teacher_jsonl(path: Path, source_kind: str, soft_majority_weight: float = 0.55) -> list[dict]:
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
                    weight = 0.80
                else:
                    weight = soft_majority_weight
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


def load_sonnet_jsonl(path: Path, neg_weight: float = 1.5) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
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
                    names.append({"tokens": toks, "weight": 1.0})
                else:
                    fixed_phrases.append(
                        {
                            "tokens": toks,
                            "type": p.get("type", "idiom"),
                            "weight": 1.0,
                            "votes": 3,
                        }
                    )
            rows.append(
                {
                    "id": r["id"],
                    "lang": r["lang"],
                    "source_kind": "sonnet_v4_book",
                    "tokens": [t["form"] for t in r["tokens"]],
                    "token_ids": [int(t["id"]) for t in r["tokens"]],
                    "fixed_phrases": fixed_phrases,
                    "names": names,
                    "masked_phrases": [],
                    "has_name_labels": True,
                    "neg_weight": neg_weight,
                }
            )
    return rows


def load_parseme_train(parseme_dir: Path) -> list[dict]:
    rows: list[dict] = []
    for pfile in sorted(parseme_dir.glob("*.json")):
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


def build_polish_teacher_sample(teacher_rows: list[dict], seed: int = 967) -> list[dict]:
    by_lang: dict[str, list[dict]] = defaultdict(list)
    for r in teacher_rows:
        has_unanimous = any(int(p.get("votes", 0)) >= 3 for p in r["fixed_phrases"])
        no_single_votes = len(r["masked_phrases"]) == 0
        if has_unanimous and no_single_votes:
            by_lang[r["lang"]].append(r)

    rng = random.Random(seed)
    sampled: list[dict] = []
    for lang in sorted(by_lang.keys()):
        bucket = list(by_lang[lang])
        rng.shuffle(bucket)
        keep_n = max(1, int(round(len(bucket) * 0.25)))
        sampled.extend(bucket[:keep_n])
    return sampled


def build_vocab(tokenizer, train_rows: list[dict], pool_dir: Path, eval_dir: Path, min_freq: int = 1) -> tuple[list[int], float]:
    freq: Counter[int] = Counter()
    texts: list[str] = [" ".join(r["tokens"]) for r in train_rows]

    for pfile in sorted(pool_dir.glob("*.jsonl")):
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
    for efile in sorted(eval_dir.glob("*.json")):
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


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Student v4 Stage A & Stage B datasets")
    parser.add_argument("--artifacts-dir", type=Path, default=REPO_ROOT)
    parser.add_argument("--sonnet-path", type=Path, default=None)
    parser.add_argument("--sonnet-neg-weight", type=float, default=1.5)
    parser.add_argument("--sonnet-copies", type=int, default=2)
    parser.add_argument("--seed", type=int, default=967)
    args = parser.parse_args()

    data_dir = args.artifacts_dir / "data"
    ckpt_dir = args.artifacts_dir / "checkpoints" / "v4"
    tok_out_dir = ckpt_dir / "tokenizer"
    train_out_dir = data_dir / "train"
    train_out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tok_out_dir.mkdir(parents=True, exist_ok=True)

    sonnet_path = args.sonnet_path or (data_dir / "v4" / "sonnet-book-12k-labelled.jsonl")
    if not sonnet_path.exists():
        raise FileNotFoundError(f"Missing Sonnet labels: {sonnet_path}")

    teacher_rows = load_teacher_jsonl(data_dir / "pilot" / "pilot-12k-labelled.jsonl", "pilot_teacher")
    teacher_rows.extend(load_teacher_jsonl(data_dir / "active" / "active-8k-labelled.jsonl", "active_v1_teacher"))
    teacher_rows.extend(load_teacher_jsonl(data_dir / "active" / "active-24k-labelled.jsonl", "active_v2_teacher"))
    teacher_rows.extend(load_teacher_jsonl(data_dir / "active" / "active-10.5k-labelled.jsonl", "active_v3_teacher"))
    parseme_rows = load_parseme_train(data_dir / "parseme-train")
    sonnet_rows = load_sonnet_jsonl(sonnet_path, neg_weight=args.sonnet_neg_weight)

    stage_a_rows = list(teacher_rows) + list(parseme_rows)
    for _ in range(args.sonnet_copies):
        stage_a_rows.extend(sonnet_rows)

    polish_teacher = build_polish_teacher_sample(teacher_rows, seed=args.seed)
    stage_b_rows = list(sonnet_rows) + polish_teacher + list(parseme_rows)

    stage_a_path = train_out_dir / "v4-train.jsonl"
    stage_b_path = train_out_dir / "v4-polish.jsonl"
    write_jsonl(stage_a_path, stage_a_rows)
    write_jsonl(stage_b_path, stage_b_rows)

    print(f"Wrote {stage_a_path}: {len(stage_a_rows)} rows ({dict(Counter(r['source_kind'] for r in stage_a_rows))})")
    print(f"  sonnet_v4_book unique={len(sonnet_rows)}, copies={args.sonnet_copies}, neg_weight={args.sonnet_neg_weight}")
    print(f"  per_lang={dict(sorted(Counter(r['lang'] for r in stage_a_rows).items()))}")
    print(f"Wrote {stage_b_path}: {len(stage_b_rows)} rows ({dict(Counter(r['source_kind'] for r in stage_b_rows))})")
    print(f"  per_lang={dict(sorted(Counter(r['lang'] for r in stage_b_rows).items()))}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.save_pretrained(str(tok_out_dir))
    print(f"Saved local tokenizer to {tok_out_dir}")

    keep_ids, oov_rate = build_vocab(tokenizer, stage_a_rows, data_dir / "pool", data_dir / "eval", min_freq=1)
    orig_vocab = len(tokenizer)
    vocab_path = ckpt_dir / "vocab_keep_ids.json"
    vocab_meta = {
        "model_id": MODEL_ID,
        "min_freq": 1,
        "val_oov_rate": oov_rate,
        "orig_vocab_size": orig_vocab,
        "pruned_vocab_size": len(keep_ids),
        "keep_ids": keep_ids,
        "unk_token_id": tokenizer.unk_token_id if tokenizer.unk_token_id is not None else 0,
    }
    vocab_path.write_text(json.dumps(vocab_meta), encoding="utf-8")
    print(
        f"Wrote {vocab_path}: pruned vocab {len(keep_ids)} / {orig_vocab} "
        f"({len(keep_ids) / orig_vocab * 100:.1f}%), val OOV={oov_rate * 100:.3f}%"
    )


if __name__ == "__main__":
    main()
