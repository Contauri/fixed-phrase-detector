"""Export compact mobile BPE tokenizer files and 24-sentence INT8 parity fixture for Android."""

from __future__ import annotations

import argparse
import gzip
import json
import re
import struct
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer
from ai_edge_litert.interpreter import Interpreter

from model import decode_fixed_phrases
from train_v3 import APP_LANGUAGES, encode_words

MWE_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = MWE_ROOT / "data"
EVAL_DIR = DATA_DIR / "eval"
TOK_JSON_PATH = MWE_ROOT / "checkpoints" / "v3" / "tokenizer" / "tokenizer.json"
TOK_DIR = MWE_ROOT / "checkpoints" / "v3" / "tokenizer"
SHIP_DIR = MWE_ROOT / "checkpoints" / "ship"
TFLITE_PATH = SHIP_DIR / "mwe_student_int8.tflite"
THRESH_PATH = SHIP_DIR / "thresholds.json"

VOCAB_OUT = SHIP_DIR / "mwe_bpe_vocab.txt"
MERGES_OUT = SHIP_DIR / "mwe_bpe_merges.txt"
BIN_OUT = SHIP_DIR / "mwe_bpe.bin"
FIXTURE_OUT = SHIP_DIR / "parity_fixture.json"

SEQ_LEN = 80
MAX_WORDS = 48
BOS_ID = 2
EOS_ID = 1
PAD_ID = 0
UNK_ID = 3

TOKEN_RE = re.compile(r"[^\W\d_]+(?:[·'\u2019-][^\W\d_]+)*|\d+(?:[.,:/-]\d+)*|[^\s\w]", re.UNICODE)
WORD_CHAR_RE = re.compile(r"\w", re.UNICODE)


class StandaloneGemmaBpe:
    """Pure reference BPE matching mmBERT-small tokenizer.json (for 1:1 Kotlin port)."""

    def __init__(self, vocab: dict[str, int], merges: list[tuple[str, str]]) -> None:
        self.vocab = vocab
        self.merge_ranks: dict[tuple[str, str], int] = {pair: idx for idx, pair in enumerate(merges)}
        self.cache: dict[str, list[int]] = {}

    def _encode_piece(self, piece: str) -> list[int]:
        cached = self.cache.get(piece)
        if cached is not None:
            return cached

        # Note: byte_fallback=True replaces unknown chars with UTF-8 <0xXX> tokens.
        symbols: list[str] = []
        for ch in piece:
            if ch in self.vocab:
                symbols.append(ch)
            else:
                for b in ch.encode("utf-8"):
                    bt = f"<0x{b:02X}>"
                    symbols.append(bt if bt in self.vocab else "<unk>")

        if len(symbols) >= 2:
            while True:
                best_rank = None
                best_pair = None
                for i in range(len(symbols) - 1):
                    pair = (symbols[i], symbols[i + 1])
                    rank = self.merge_ranks.get(pair)
                    if rank is not None and (best_rank is None or rank < best_rank):
                        best_rank = rank
                        best_pair = pair
                if best_pair is None:
                    break
                left, right = best_pair
                merged = left + right
                new_symbols: list[str] = []
                i = 0
                while i < len(symbols):
                    if i + 1 < len(symbols) and symbols[i] == left and symbols[i + 1] == right:
                        new_symbols.append(merged)
                        i += 2
                    else:
                        new_symbols.append(symbols[i])
                        i += 1
                symbols = new_symbols
                if len(symbols) < 2:
                    break

        ids = [self.vocab.get(sym, UNK_ID) for sym in symbols]
        self.cache[piece] = ids
        return ids

    def encode_words(
        self,
        words: list[str],
        token_ids: list[int],
        max_seq_len: int = SEQ_LEN,
    ) -> tuple[list[int], list[tuple[int, int]], list[int]]:
        input_ids: list[int] = [BOS_ID]
        spans: list[tuple[int, int]] = []
        kept_tids: list[int] = []

        # Reserve 1 slot for trailing EOS (matching HF truncation max_length=max_seq_len).
        limit = max_seq_len - 1
        for word, tid in zip(words, token_ids):
            if len(input_ids) >= limit:
                break
            norm = word.replace(" ", "▁")
            # Metaspace(prepend_scheme='always', split=True): prepend '▁' and split on '▁'.
            prefixed = norm if norm.startswith("▁") else ("▁" + norm)
            pieces = re.findall(r"▁[^▁]*|[^▁]+", prefixed)
            sub_ids: list[int] = []
            for p in pieces:
                sub_ids.extend(self._encode_piece(p))
            if not sub_ids:
                continue
            start = len(input_ids)
            for sid in sub_ids:
                if len(input_ids) >= limit:
                    break
                input_ids.append(sid)
            end = len(input_ids)
            if end > start:
                spans.append((start, end))
                kept_tids.append(tid)

        input_ids.append(EOS_ID)
        return input_ids, spans, kept_tids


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Export mobile BPE tokenizer and parity fixture")
    parser.add_argument("--artifacts-dir", type=Path, default=MWE_ROOT)
    parser.add_argument("--ship-dir", type=Path, default=None)
    args = parser.parse_args()

    artifacts_dir = args.artifacts_dir.resolve()
    eval_dir = artifacts_dir / "data" / "eval"
    tok_dir = artifacts_dir / "checkpoints" / "v3" / "tokenizer"
    tok_json_path = tok_dir / "tokenizer.json"
    ship_dir = args.ship_dir.resolve() if args.ship_dir else (artifacts_dir / "checkpoints" / "ship")
    tflite_path = ship_dir / "mwe_student_int8.tflite"
    thresh_path = ship_dir / "thresholds.json"
    vocab_out = ship_dir / "mwe_bpe_vocab.txt"
    merges_out = ship_dir / "mwe_bpe_merges.txt"
    bin_out = ship_dir / "mwe_bpe.bin"
    fixture_out = ship_dir / "parity_fixture.json"

    ship_dir.mkdir(parents=True, exist_ok=True)
    raw_tok = json.loads(tok_json_path.read_text(encoding="utf-8"))
    vocab: dict[str, int] = dict(raw_tok["model"]["vocab"])
    merges: list[tuple[str, str]] = [
        (pair[0], pair[1]) if isinstance(pair, list) else tuple(pair.split(" ", 1))
        for pair in raw_tok["model"]["merges"]
    ]

    # Verify byte tokens exist for bytes whose single-char form is not directly in vocab.
    missing_bytes = [
        f"<0x{b:02X}>" for b in range(256)
        if f"<0x{b:02X}>" not in vocab and (b >= 128 or chr(b) not in vocab)
    ]
    assert not missing_bytes, f"Missing byte fallback tokens: {missing_bytes[:5]}"

    ref_bpe = StandaloneGemmaBpe(vocab, merges)
    hf_tok = AutoTokenizer.from_pretrained(str(tok_dir))

    # 1. Verify 100.0% parity across 240 real sentences (20 per language from eval val splits).
    total = 0
    matched = 0
    mismatches = []
    eval_by_lang: dict[str, list[dict]] = {}
    for lang in APP_LANGUAGES:
        ep = eval_dir / f"{lang}.json"
        data = json.loads(ep.read_text(encoding="utf-8"))
        sents = data.get("val", [])[:20]
        eval_by_lang[lang] = data.get("val", [])
        for s in sents:
            toks = s.get("tokens") or tokenize_surface(s["text"])
            words = [t["form"] for t in toks]
            tids = [int(t["id"]) for t in toks]
            hf_ids, hf_spans, hf_tids = encode_words(hf_tok, words, tids, max_seq_len=SEQ_LEN)
            my_ids, my_spans, my_tids = ref_bpe.encode_words(words, tids, max_seq_len=SEQ_LEN)
            total += 1
            if hf_ids == my_ids and hf_spans == my_spans and hf_tids == my_tids:
                matched += 1
            elif len(mismatches) < 10:
                mismatches.append(
                    {
                        "lang": lang,
                        "text": s["text"][:100],
                        "hf_ids": hf_ids[:20],
                        "my_ids": my_ids[:20],
                        "hf_len": len(hf_ids),
                        "my_len": len(my_ids),
                    }
                )

    print(f"Tokenizer parity: {matched}/{total} ({matched / max(1, total) * 100:.2f}%)", flush=True)
    if mismatches:
        print("First mismatches:")
        for mm in mismatches:
            print(" ", mm)
        raise SystemExit(1)

    # 2. Save compact mobile vocab + merges files (tab-separated, JSON-escaped token strings
    # so whitespace/newlines/control chars round-trip losslessly).
    id_to_tok = [""] * (max(vocab.values()) + 1)
    for tok_str, tid in vocab.items():
        id_to_tok[tid] = tok_str
    vocab_out.write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in id_to_tok) + "\n", encoding="utf-8")
    merges_out.write_text(
        "\n".join(f"{json.dumps(a, ensure_ascii=False)}\t{json.dumps(b, ensure_ascii=False)}" for a, b in merges) + "\n",
        encoding="utf-8",
    )

    v_raw = vocab_out.stat().st_size
    m_raw = merges_out.stat().st_size
    v_gz = len(gzip.compress(vocab_out.read_bytes(), compresslevel=6))
    m_gz = len(gzip.compress(merges_out.read_bytes(), compresslevel=6))
    print(
        f"Saved vocab:  {vocab_out} ({v_raw/1e6:.2f} MB raw, {v_gz/1e6:.2f} MB gzip)",
        flush=True,
    )
    print(
        f"Saved merges: {merges_out} ({m_raw/1e6:.2f} MB raw, {m_gz/1e6:.2f} MB gzip)",
        flush=True,
    )
    print(f"Total tokenizer: {(v_raw + m_raw)/1e6:.2f} MB raw, {(v_gz + m_gz)/1e6:.2f} MB gzip", flush=True)

    # 2b. Save flat little-endian binary tokenizer (MBPE v1) for fast mobile load.
    pool = bytearray()
    offsets: list[int] = [0]
    for tok_str in id_to_tok:
        pool.extend(tok_str.encode("utf-8"))
        offsets.append(len(pool))

    merge_triples: list[tuple[int, int, int]] = []
    skipped_merges = 0
    for left, right in merges:
        left_id = vocab.get(left)
        right_id = vocab.get(right)
        merged_id = vocab.get(left + right)
        if left_id is None or right_id is None or merged_id is None:
            skipped_merges += 1
            continue
        merge_triples.append((left_id, right_id, merged_id))
    assert skipped_merges == 0, f"Expected all merges in vocab, skipped {skipped_merges}"

    with bin_out.open("wb") as fh:
        fh.write(struct.pack("<4sIIII", b"MBPE", 1, len(id_to_tok), len(merge_triples), len(pool)))
        fh.write(pool)
        fh.write(struct.pack(f"<{len(offsets)}I", *offsets))
        flat_triples: list[int] = []
        for l_id, r_id, m_id in merge_triples:
            flat_triples.extend((l_id, r_id, m_id))
        fh.write(struct.pack(f"<{len(flat_triples)}I", *flat_triples))

    bin_raw = bin_out.stat().st_size
    bin_gz = len(gzip.compress(bin_out.read_bytes(), compresslevel=6))
    print(f"Saved binary: {bin_out} ({bin_raw/1e6:.2f} MB raw, {bin_gz/1e6:.2f} MB gzip)", flush=True)

    # 3. Export 24-sentence parity fixture (2 per language, preferring contiguous + discontinuous hits).
    thresh = json.loads(thresh_path.read_text(encoding="utf-8"))
    app_lang_map = thresh["app_lang_map"]
    interp = Interpreter(model_path=str(tflite_path), num_threads=4)
    interp.allocate_tensors()
    in_d = interp.get_input_details()
    out_d = interp.get_output_details()

    fixture_rows: list[dict] = []
    for lang in APP_LANGUAGES:
        t_key = app_lang_map[lang]
        hp_tt, hp_pt = thresh["per_lang"][t_key]["hp"]
        f1_tt, f1_pt = thresh["per_lang"][t_key]["f1"]

        best_cont = None
        best_disc = None
        fallback = None

        for s in eval_by_lang[lang]:
            toks = s.get("tokens") or tokenize_surface(s["text"])
            words = [t["form"] for t in toks]
            tids = [int(t["id"]) for t in toks]
            input_ids, spans, kept_tids = ref_bpe.encode_words(words, tids, max_seq_len=SEQ_LEN)
            if not spans or len(spans) > MAX_WORDS:
                continue
            ids_arr = np.full((1, SEQ_LEN), PAD_ID, dtype=np.int64)
            mask_arr = np.zeros((1, SEQ_LEN), dtype=np.int64)
            pool_arr = np.zeros((1, MAX_WORDS, SEQ_LEN), dtype=np.float32)
            ids_arr[0, : len(input_ids)] = input_ids
            mask_arr[0, : len(input_ids)] = 1
            for pos, (st, en) in enumerate(spans):
                pool_arr[0, pos, st:en] = 1.0 / max(1, en - st)

            for d in in_d:
                sh = tuple(d["shape"].tolist())
                if sh == (1, MAX_WORDS, SEQ_LEN):
                    interp.set_tensor(d["index"], pool_arr.astype(d["dtype"]))
                elif "mask" in d["name"].lower():
                    interp.set_tensor(d["index"], mask_arr.astype(d["dtype"]))
                else:
                    interp.set_tensor(d["index"], ids_arr.astype(d["dtype"]))
            interp.invoke()
            out_tensors = [interp.get_tensor(d["index"]) for d in out_d]
            lt_tok = next(t for t in out_tensors if t.shape[-1] == 2)
            lt_pair = next(t for t in out_tensors if t.shape[-1] == MAX_WORDS)
            w = len(spans)
            tp = sigmoid(lt_tok[0, :w, 0]).tolist()
            pp = sigmoid(lt_pair[0, :w, :w]).tolist()
            hp_phrases = decode_fixed_phrases(tp, pp, kept_tids, hp_tt, hp_pt)
            f1_phrases = decode_fixed_phrases(tp, pp, kept_tids, f1_tt, f1_pt)

            rec = {
                "lang": lang,
                "thresh_key": t_key,
                "text": s["text"],
                "words": words,
                "token_ids": tids,
                "kept_token_ids": kept_tids,
                "input_ids": [int(x) for x in ids_arr[0].tolist()],
                "attention_mask": [int(x) for x in mask_arr[0].tolist()],
                "word_spans": [[a, b] for a, b in spans],
                "tok_thresh": hp_tt,
                "pair_thresh": hp_pt,
                "phrases": [list(p) for p in hp_phrases],
                "f1_tok_thresh": f1_tt,
                "f1_pair_thresh": f1_pt,
                "f1_phrases": [list(p) for p in f1_phrases],
            }
            if fallback is None:
                fallback = rec
            has_disc = any(p[-1] - p[0] + 1 > len(p) for p in f1_phrases)
            has_cont = any(p[-1] - p[0] + 1 == len(p) for p in f1_phrases)
            if best_disc is None and has_disc:
                best_disc = rec
            elif best_cont is None and (hp_phrases or has_cont):
                best_cont = rec
            if best_disc is not None and best_cont is not None:
                break

        picked = [x for x in (best_cont, best_disc) if x is not None]
        if len(picked) < 2 and fallback is not None and fallback not in picked:
            picked.append(fallback)
        fixture_rows.extend(picked[:2])

    fixture_out.write_text(json.dumps(fixture_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {fixture_out}: {len(fixture_rows)} rows across {len(APP_LANGUAGES)} languages", flush=True)


if __name__ == "__main__":
    main()
