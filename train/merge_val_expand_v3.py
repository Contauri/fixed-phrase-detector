"""Idempotently merge labelled val_expand_v3 rows into eval and eval-prelabelled JSON files."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

MWE_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = MWE_ROOT / "data"
EVAL_DIR = DATA_DIR / "eval"
EVAL_PRELABEL_DIR = DATA_DIR / "eval-prelabelled"
PARSEME_TRAIN_DIR = DATA_DIR / "parseme-train"
LABELLED_PATH = EVAL_DIR / "val_expand_v3_labelled.jsonl"
TRAIN_FILES = [
    DATA_DIR / "pilot" / "pilot-12k-labelled.jsonl",
    DATA_DIR / "active" / "active-8k-labelled.jsonl",
    DATA_DIR / "active" / "active-24k-labelled.jsonl",
]
TARGET_NAMES = ["es", "ca", "it", "pt_teacher", "nl_teacher", "en_teacher"]

TOKEN_RE = re.compile(r"[^\W\d_]+(?:[·'\u2019-][^\W\d_]+)*|\d+(?:[.,:/-]\d+)*|[^\s\w]", re.UNICODE)
WORD_CHAR_RE = re.compile(r"\w", re.UNICODE)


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


def load_train_hashes_and_ngrams() -> tuple[set[str], set[str]]:
    hashes: set[str] = set()
    ngrams: set[str] = set()
    for p in TRAIN_FILES:
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                hashes.add(r["hash"])
                ngrams.update(five_grams(r.get("tokens", [])))
    for pfile in sorted(PARSEME_TRAIN_DIR.glob("*.json")):
        data = json.loads(pfile.read_text(encoding="utf-8"))
        for s in data.get("sentences", []):
            if "hash" in s:
                hashes.add(s["hash"])
            ngrams.update(five_grams(s.get("tokens", [])))
    return hashes, ngrams


def main() -> None:
    train_hashes, train_ngrams = load_train_hashes_and_ngrams()
    by_name: dict[str, list[dict]] = defaultdict(list)
    with LABELLED_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            by_name[r["evalFile"]].append(r)

    assert sorted(by_name.keys()) == sorted(TARGET_NAMES), f"Unexpected evalFile keys: {sorted(by_name.keys())}"

    for name in TARGET_NAMES:
        eval_path = EVAL_DIR / f"{name}.json"
        pre_path = EVAL_PRELABEL_DIR / f"{name}.json"
        eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
        pre_data = json.loads(pre_path.read_text(encoding="utf-8"))

        orig_test_hashes_eval = [s["hash"] for s in eval_data["test"]]
        orig_test_hashes_pre = [s["hash"] for s in pre_data["test"]]
        test_hash_set = set(orig_test_hashes_eval) | set(orig_test_hashes_pre)
        test_ngrams: set[str] = set()
        for s in eval_data["test"]:
            test_ngrams.update(five_grams(s.get("tokens", [])))

        existing_eval_val = {s["hash"] for s in eval_data["val"]}
        existing_pre_val = {s["hash"] for s in pre_data["val"]}

        added_eval = 0
        added_pre = 0
        for r in by_name[name]:
            h = r["hash"]
            sigs = five_grams(r.get("tokens", []))
            assert h not in test_hash_set, f"Hash overlap with test in {name}: {h}"
            assert not any(g in test_ngrams for g in sigs), f"5-gram overlap with test in {name}: {h}"
            assert h not in train_hashes, f"Hash overlap with train in {name}: {h}"
            assert not any(g in train_ngrams for g in sigs), f"5-gram overlap with train in {name}: {h}"

            if h not in existing_eval_val:
                eval_data["val"].append(
                    {
                        "id": r["id"],
                        "lang": r["lang"],
                        "text": r["text"],
                        "tokens": r["tokens"],
                        "bucket": r["bucket"],
                        "source": r["source"],
                        "license": r["license"],
                        "hash": h,
                    }
                )
                existing_eval_val.add(h)
                added_eval += 1

            if h not in existing_pre_val:
                pre_data["val"].append(r)
                existing_pre_val.add(h)
                added_pre += 1

        assert [s["hash"] for s in eval_data["test"]] == orig_test_hashes_eval, f"test mutated in {eval_path}"
        assert [s["hash"] for s in pre_data["test"]] == orig_test_hashes_pre, f"test mutated in {pre_path}"

        eval_data["valCount"] = len(eval_data["val"])
        pre_data["valCount"] = len(pre_data["val"])
        assert eval_data["valCount"] == 250, f"Expected 250 eval val rows for {name}, got {eval_data['valCount']}"
        assert pre_data["valCount"] == 250, f"Expected 250 prelabelled val rows for {name}, got {pre_data['valCount']}"

        eval_path.write_text(json.dumps(eval_data, ensure_ascii=False, indent=2), encoding="utf-8")
        pre_path.write_text(json.dumps(pre_data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"  [{name:10s}] val={eval_data['valCount']} (+{added_eval} eval, +{added_pre} prelabelled), "
            f"test={len(eval_data['test'])} (unchanged)"
        )


if __name__ == "__main__":
    main()
