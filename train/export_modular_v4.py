#!/usr/bin/env python3
"""Export modular v4 assets: L0_L4_noemb_int8 + 12 per-language EMB4/MWE1/thresholds slices.

Reuses the winning R2 FP32 checkpoint (zero retraining) and verifies:
  - exact tensor shapes and absence of embedding matrix in L0_L4_noemb_int8.tflite
  - per-language EMB4 raw/gz size and extra OOV rate vs full 64k vocab on held-out books
  - PyTorch FP32 vs modular LiteRT logit Pearson r and 13-set Gold modeB F1 vs R2 baseline
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import shutil
import struct
import sys
import time
import unicodedata
from pathlib import Path

import litert_torch
import numpy as np
import torch
from ai_edge_litert.interpreter import Interpreter
from litert_quantizer import qtyping
from litert_quantizer.quantizer import Quantizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "train"))
sys.path.insert(0, str(REPO_ROOT / "tool"))

from emb4_binary import Emb4Reader, compile_emb4_bytes, verify_emb4_bytes  # noqa: E402
from mbpe_tokenizer import StandaloneMbpeTokenizer  # noqa: E402
from mbpe_v3 import compile_mbpe_v3_bytes, read_mbpe_vocab_strings, verify_mbpe_v3_bytes  # noqa: E402
from model_v4 import (  # noqa: E402
    MAX_CANDS,
    MAX_WORDS,
    SEQ_LEN,
    STRUCT_FEAT_DIM,
    ExportL0L4NoEmb,
    ExportL4L12,
    UnifiedMweV4,
)
from stage1_binary import Mwe1Reader, compile_language_slice, write_mwe1_bundle  # noqa: E402
from stage1_matcher import BinaryStage1Matcher, FLEX_REVERSIBLE_LANGS, tokenize_surface  # noqa: E402

verify_mod = __import__("verify-release-pack")

ALL_12 = ("en", "es", "ca", "fr", "de", "it", "pt", "nl", "pl", "sv", "ru", "uk")
CYRILLIC_LANGS = {"ru", "uk"}
GOLD_EVALS = (
    ("en_teacher", "en"), ("en", "en"), ("es", "es"), ("ca", "ca"), ("fr", "fr"),
    ("de", "de"), ("it", "it"), ("pt_teacher", "pt"), ("nl_teacher", "nl"),
    ("pl", "pl"), ("sv", "sv"), ("ru", "ru"), ("uk", "uk"),
)
WORD_PIECE_RE = re.compile(r"[^\s\d.,;:!?()\[\]{}\"'\-—–«»„“”’‘/\\|<>+=*&^%$#@~`]+")


def mk_op(op_name, num_bits: int, gran: str, regex: str = ".*", min_elems: int = 0):
    from litert_quantizer import algorithm_manager

    return {
        "regex": regex,
        "operation": op_name,
        "algorithm_key": algorithm_manager.AlgorithmName.MIN_MAX_UNIFORM_QUANT,
        "op_config": {
            "weight_tensor_config": {"num_bits": num_bits, "symmetric": True, "granularity": gran, "dtype": "INT"},
            "compute_precision": "INTEGER",
            "explicit_dequantize": False,
            "skip_checks": False,
            "min_weight_elements": min_elems,
        },
    }


def gz_bytes(path: Path) -> int:
    return len(gzip.compress(path.read_bytes(), compresslevel=6))


def load_mbpe_vocab_strings(bpe_path: Path) -> list[str]:
    return read_mbpe_vocab_strings(bpe_path.read_bytes())


def collect_lang_vocab_ids(
    lang: str,
    keep_set: set[int],
    tok: StandaloneMbpeTokenizer,
    mbpe_strings: list[str],
    train_words_by_lang: dict[str, set[str]],
    pruned_dir: Path,
    unk_id: int,
    include_script_single_chars: bool = True,
) -> list[int]:
    """Build strictly leak-free active token IDs for one language intersected with keep_set."""
    ids: set[int] = set()
    # 1) Mandatory special/byte/ASCII base tokens in keep_set.
    for tid in range(1000):
        if tid in keep_set:
            ids.add(tid)
    if unk_id in keep_set:
        ids.add(unk_id)

    # 2) All unique tokens seen in training JSONL (no dev/gold/eval leakage).
    train_words: set[str] = set(train_words_by_lang.get(lang, set()))

    # 3) All Stage 1 lexicon forms and lemma entries for this language (lowercased and capitalized variants).
    lex_words: set[str] = set()
    lex = json.loads((pruned_dir / f"lexicon_{lang}.json").read_text(encoding="utf-8"))
    if isinstance(lex, dict):
        for e in lex.get("contiguous", []):
            for w in e.get("tokens", []):
                lex_words.add(str(w))
        for e in lex.get("separable_frames", []):
            lex_words.add(str(e.get("verb_lemma", "")))
            lex_words.add(str(e.get("particle", "")))
        for e in lex.get("slot_templates", []):
            for w in e.get("pattern", []):
                lex_words.add(str(w))
        for e in lex.get("reflexive_frames", []):
            lex_words.add(str(e.get("verb_lemma", "")))
            for w in e.get("pattern", []):
                lex_words.add(str(w))
        for e in lex.get("flex_frames", []):
            for w in e.get("tokens", []):
                lex_words.add(str(w))
    lemmas = json.loads((pruned_dir / f"lemmas_{lang}.json").read_text(encoding="utf-8"))
    if isinstance(lemmas, dict):
        for k, v in lemmas.items():
            lex_words.add(str(k))
            if isinstance(v, list):
                for x in v:
                    lex_words.add(str(x))
            elif isinstance(v, str):
                lex_words.add(v)

    encoded_cache: set[str] = set()

    def add_variant(variant: str) -> None:
        if not variant or variant in ("GAP", "POSS", "REFL") or variant in encoded_cache:
            return
        encoded_cache.add(variant)
        norm = unicodedata.normalize("NFC", variant).replace(" ", "▁")
        pref = norm if norm.startswith("▁") else ("▁" + norm)
        for p in re.findall(r"▁[^▁]*|[^▁]+", pref):
            for tid in tok._encode_piece(p):
                if tid in keep_set:
                    ids.add(tid)

    for w in train_words:
        w = w.strip()
        if w:
            add_variant(w)
            add_variant(w.lower())
            add_variant(w.capitalize())
    for w in lex_words:
        w = w.strip()
        if w:
            add_variant(w.lower())
            add_variant(w.capitalize())

    # 4) All 1-char / 2-char pieces in keep_set matching the language's script (prevents UNK on rare words).
    if include_script_single_chars:
        is_cyr = lang in CYRILLIC_LANGS
        for tid in keep_set:
            if tid >= len(mbpe_strings):
                continue
            piece = mbpe_strings[tid].lstrip("▁")
            if not piece or len(piece) > 2:
                continue
            if all(ch.isalpha() for ch in piece):
                all_cyr = all("\u0400" <= ch <= "\u04ff" for ch in piece)
                all_lat = all(ord(ch) < 0x0250 or "\u1e00" <= ch <= "\u1eff" for ch in piece)
                if (is_cyr and all_cyr) or ((not is_cyr) and all_lat):
                    ids.add(tid)

    return sorted(ids)


def resolve_eval_path(eval_dir: Path, eval_name: str) -> Path | None:
    pre = eval_dir.parent / "eval-prelabelled" / f"{eval_name}.json"
    if pre.is_file():
        return pre
    p = eval_dir / f"{eval_name}.json"
    return p if p.is_file() else None


def measure_extra_oov_rate(lang: str, lang_id_set: set[int], keep_set: set[int], tok: StandaloneMbpeTokenizer, eval_dir: Path) -> tuple[float, int, int]:
    """Measure extra OOV rate on held-out eval texts relative to full 64k keep_set."""
    names = [lang]
    if lang in ("en", "nl", "pt"):
        names.append(f"{lang}_teacher")
    total_in_64k = 0
    extra_oov = 0
    for name in names:
        p = resolve_eval_path(eval_dir, name)
        if p is None:
            continue
        raw = json.loads(p.read_text(encoding="utf-8"))
        rows = list(raw.get("val", [])) + list(raw.get("test", []))
        for r in rows[:500]:
            td = r["tokens"][:MAX_WORDS]
            words = [str(t["form"]) for t in td]
            tids = [int(t["id"]) for t in td]
            input_ids, attn, _, _ = tok.encode_words(words, tids)
            for tid, m in zip(input_ids, attn):
                if m == 0:
                    continue
                if tid in keep_set:
                    total_in_64k += 1
                    if tid not in lang_id_set:
                        extra_oov += 1
    rate = (extra_oov / total_in_64k * 100.0) if total_in_64k else 0.0
    return rate, extra_oov, total_in_64k


def export_l0_l4_noemb(core: UnifiedMweV4, out_dir: Path, force: bool = False) -> tuple[Path, Path]:
    fp32_path = out_dir / "mwe_v4_L0_L4_noemb_fp32.tflite"
    int8_path = out_dir / "mwe_v4_L0_L4_noemb_int8.tflite"
    if force or not fp32_path.is_file():
        ex_lo = (
            torch.zeros((1, SEQ_LEN, core.hidden_size), dtype=torch.float32),
            torch.ones((1, SEQ_LEN), dtype=torch.long),
            torch.zeros((1, MAX_WORDS, SEQ_LEN), dtype=torch.float32),
            torch.zeros((1, MAX_WORDS), dtype=torch.float32),
            torch.zeros((1, MAX_CANDS, MAX_WORDS), dtype=torch.float32),
            torch.zeros((1, MAX_CANDS, MAX_WORDS), dtype=torch.float32),
            torch.zeros((1, MAX_CANDS, MAX_WORDS), dtype=torch.float32),
            torch.zeros((1, MAX_CANDS, MAX_WORDS), dtype=torch.float32),
            torch.zeros((1, MAX_CANDS, MAX_WORDS), dtype=torch.float32),
            torch.zeros((1, MAX_CANDS, STRUCT_FEAT_DIM), dtype=torch.float32),
        )
        print("Converting ExportL0L4NoEmb -> FP32 LiteRT...", flush=True)
        litert_torch.convert(ExportL0L4NoEmb(core).eval(), ex_lo).export(str(fp32_path))
    if force or not int8_path.is_file():
        print("Quantizing ExportL0L4NoEmb -> INT8 channelwise LiteRT...", flush=True)
        Quantizer(
            str(fp32_path),
            quantization_recipe=[mk_op(qtyping.TFLOperationName.ALL_SUPPORTED, 8, "CHANNELWISE")],
        ).quantize(serialize_to_path=str(int8_path))

    verify_lo_l4_noemb_tflite(int8_path, core.hidden_size)
    return fp32_path, int8_path


def export_l4_l12(core: UnifiedMweV4, out_dir: Path, force: bool = False) -> tuple[Path, Path]:
    fp32_path = out_dir / "mwe_v4_L4_L12_fp32.tflite"
    int8_path = out_dir / "mwe_v4_L4_L12_int8.tflite"
    if force or not fp32_path.is_file():
        ex_hi = (
            torch.zeros((1, SEQ_LEN, core.hidden_size), dtype=torch.float32),
            torch.ones((1, SEQ_LEN), dtype=torch.long),
            torch.zeros((1, MAX_WORDS, SEQ_LEN), dtype=torch.float32),
            torch.zeros((1, MAX_WORDS), dtype=torch.float32),
            torch.zeros((1, MAX_CANDS, MAX_WORDS), dtype=torch.float32),
            torch.zeros((1, MAX_CANDS, MAX_WORDS), dtype=torch.float32),
            torch.zeros((1, MAX_CANDS, MAX_WORDS), dtype=torch.float32),
            torch.zeros((1, MAX_CANDS, MAX_WORDS), dtype=torch.float32),
            torch.zeros((1, MAX_CANDS, MAX_WORDS), dtype=torch.float32),
            torch.zeros((1, MAX_CANDS, STRUCT_FEAT_DIM), dtype=torch.float32),
        )
        print("Converting ExportL4L12 -> FP32 LiteRT...", flush=True)
        litert_torch.convert(ExportL4L12(core).eval(), ex_hi).export(str(fp32_path))
    if force or not int8_path.is_file():
        print("Quantizing ExportL4L12 -> INT8 channelwise LiteRT...", flush=True)
        Quantizer(
            str(fp32_path),
            quantization_recipe=[mk_op(qtyping.TFLOperationName.ALL_SUPPORTED, 8, "CHANNELWISE")],
        ).quantize(serialize_to_path=str(int8_path))

    hi = Interpreter(model_path=str(int8_path))
    hi.allocate_tensors()
    assert len(hi.get_input_details()) == 10, f"Expected 10 inputs in L4_L12, got {len(hi.get_input_details())}"
    assert len(hi.get_output_details()) == 3, f"Expected 3 outputs in L4_L12, got {len(hi.get_output_details())}"
    raw_mb = int8_path.stat().st_size / (1024 * 1024)
    print(f"L4_L12_int8 verified: raw={raw_mb:.2f} MB, gz={gz_bytes(int8_path) / (1024 * 1024):.2f} MB", flush=True)
    return fp32_path, int8_path


def verify_lo_l4_noemb_tflite(int8_path: Path, hidden_size: int) -> None:
    # Sanity-check exported signature and ensure embedding matrix is absent.
    lo = Interpreter(model_path=str(int8_path))
    lo.allocate_tensors()
    in_d = lo.get_input_details()
    out_d = lo.get_output_details()
    assert len(in_d) == 10, f"Expected 10 inputs, got {len(in_d)}"
    assert len(out_d) == 4, f"Expected 4 outputs, got {len(out_d)}"
    lo_in = verify_mod.map_inputs(lo)
    in0 = next(d for d in in_d if d["index"] == lo_in[0])
    in1 = next(d for d in in_d if d["index"] == lo_in[1])
    assert tuple(int(v) for v in in0["shape"]) == (1, SEQ_LEN, hidden_size), f"Bad input[0] shape: {in0['shape']}"
    assert in0["dtype"] == np.float32, f"Bad input[0] dtype: {in0['dtype']}"
    assert tuple(int(v) for v in in1["shape"]) == (1, SEQ_LEN), f"Bad input[1] shape: {in1['shape']}"
    raw_mb = int8_path.stat().st_size / (1024 * 1024)
    assert raw_mb < 12.0, f"L0_L4_noemb_int8 unexpectedly large ({raw_mb:.2f} MB); emb_table may still be inside!"
    print(f"L0_L4_noemb_int8 verified: raw={raw_mb:.2f} MB, gz={gz_bytes(int8_path) / (1024 * 1024):.2f} MB", flush=True)


def run_modular_sentence(lo, hi, lo_in, lo_out, hi_in, hi_out, emb_reader: Emb4Reader, core_emb: Emb4Reader, tens: list) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    ids_list = tens[0][0].tolist()
    embeds = emb_reader.embed_sequence_with_fallback_np(ids_list, core_emb)
    lo_tens = [embeds] + tens[1:]
    t0 = time.perf_counter()
    for idx, arr in zip(lo_in, lo_tens):
        lo.set_tensor(idx, arr)
    lo.invoke()
    h4 = np.asarray(lo.get_tensor(lo_out["h4"]))
    t4 = np.asarray(lo.get_tensor(lo_out["tok"]))
    p4 = np.asarray(lo.get_tensor(lo_out["pair"]))
    c4 = np.asarray(lo.get_tensor(lo_out["cand"]))
    dt_lo = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    for idx, arr in zip(hi_in, [h4] + tens[1:]):
        hi.set_tensor(idx, arr)
    hi.invoke()
    t12 = np.asarray(hi.get_tensor(hi_out["tok"]))
    p12 = np.asarray(hi.get_tensor(hi_out["pair"]))
    c12 = np.asarray(hi.get_tensor(hi_out["cand"]))
    dt_hi = (time.perf_counter() - t1) * 1000.0
    return h4, t4, p4, c4, t12, p12, c12, dt_lo, dt_hi


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"p": round(p, 4), "r": round(r, 4), "f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--hi-model", type=Path, default=None)
    parser.add_argument("--bpe-bin", required=True, type=Path)
    parser.add_argument("--v3-thresholds", required=True, type=Path)
    parser.add_argument("--pruned-dir", required=True, type=Path)
    parser.add_argument("--fastpath-blocklist", required=True, type=Path)
    parser.add_argument("--train-jsonl", required=True, type=Path)
    parser.add_argument("--dev-jsonl", required=True, type=Path)
    parser.add_argument("--eval-dir", required=True, type=Path)
    parser.add_argument("--r2-eval-json", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--force-export", action="store_true")
    parser.add_argument("--reuse-base-tflite", type=Path, help="Copy pre-exported L0_L4_noemb and L4_L12 int8 TFLite files from this dir")
    parser.add_argument("--model-version", default="", help="Override base_config.json model_version (defaults to thresholds file)")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--max-gold-rows", type=int, default=0)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    base_dir = args.out_dir / "base"
    langs_dir = args.out_dir / "lang"
    work_dir = args.out_dir / "work"
    base_dir.mkdir(parents=True, exist_ok=True)
    langs_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    keep_ids: list[int] = [int(x) for x in ckpt["keep_ids"]]
    keep_set = set(keep_ids)
    unk_id = int(ckpt["unk_orig_id"])
    core = UnifiedMweV4(
        ckpt["model_id"],
        keep_ids=keep_ids,
        num_layers=int(ckpt["num_layers"]),
        exit_layer=int(ckpt["exit_layer"]),
        emb_rank=int(ckpt["emb_rank"]),
        unk_orig_id=unk_id,
        attn_impl="eager",
        dropout=0.0,
        init_svd=False,
        export_mode=True,
    )
    core.load_state_dict(ckpt["state_dict"])
    core.eval()

    lo_dst = base_dir / "mwe_v4_L0_L4_noemb_int8.tflite"
    hi_dst = base_dir / "mwe_v4_L4_L12_int8.tflite"
    bpe_dst = base_dir / "mwe_bpe.bin"
    if args.reuse_base_tflite is not None:
        src_lo = args.reuse_base_tflite / "mwe_v4_L0_L4_noemb_int8.tflite"
        src_hi = args.reuse_base_tflite / "mwe_v4_L4_L12_int8.tflite"
        shutil.copy2(src_lo, lo_dst)
        shutil.copy2(src_hi, hi_dst)
        verify_lo_l4_noemb_tflite(lo_dst, core.hidden_size)
        print(f"Reused base TFLite files from {args.reuse_base_tflite}", flush=True)
    else:
        _, lo_int8_work = export_l0_l4_noemb(core, work_dir, force=args.force_export)
        shutil.copy2(lo_int8_work, lo_dst)
        if args.hi_model is not None:
            shutil.copy2(args.hi_model, hi_dst)
        else:
            _, hi_int8_work = export_l4_l12(core, work_dir, force=args.force_export)
            shutil.copy2(hi_int8_work, hi_dst)
    mbpe_strings = load_mbpe_vocab_strings(args.bpe_bin)
    raw_bpe = compile_mbpe_v3_bytes(args.bpe_bin.read_bytes())
    verify_mbpe_v3_bytes(raw_bpe)
    bpe_dst.write_bytes(raw_bpe)

    v3_thresh = json.loads(args.v3_thresholds.read_text(encoding="utf-8"))

    # Gather training vocabulary per language (strictly no dev/eval/gold sentences).
    print("Scanning train JSONL for per-language vocabularies...", flush=True)
    train_words_by_lang: dict[str, set[str]] = {l: set() for l in ALL_12}
    with args.train_jsonl.open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            lang = r.get("lang")
            if lang not in train_words_by_lang:
                continue
            for w in r.get("tokens", []):
                train_words_by_lang[lang].add(str(w))

    tok = StandaloneMbpeTokenizer(bpe_dst)
    emb_weights_np = core.emb_table.weight.detach().float().cpu().numpy()
    orig_to_pruned_np = ckpt["state_dict"]["orig_to_pruned"].cpu().numpy()

    # Pass 1: collect full per-language token sets and compute shared core (>= 6 langs + 0..999 + UNK).
    print("Computing per-language vocabularies and shared emb_core.bin...", flush=True)
    lang_full_tids: dict[str, list[int]] = {}
    freq_across_langs: dict[int, int] = {}
    for lang in ALL_12:
        tids = collect_lang_vocab_ids(
            lang, keep_set, tok, mbpe_strings, train_words_by_lang, args.pruned_dir, unk_id
        )
        lang_full_tids[lang] = tids
        for tid in tids:
            freq_across_langs[tid] = freq_across_langs.get(tid, 0) + 1

    core_id_set = {tid for tid, c in freq_across_langs.items() if c >= 6}
    for tid in range(1000):
        if tid in keep_set:
            core_id_set.add(tid)
    core_id_set.add(unk_id)
    core_tids = sorted(core_id_set)
    core_pruned_rows = orig_to_pruned_np[np.asarray(core_tids, dtype=np.int64)]
    core_emb_raw = compile_emb4_bytes(core_tids, emb_weights_np[core_pruned_rows], unk_token_id=unk_id, block_size=32)
    core_emb_info = verify_emb4_bytes(core_emb_raw)
    core_emb_path = base_dir / "emb_core.bin"
    core_emb_path.write_bytes(core_emb_raw)
    core_emb_reader = Emb4Reader(core_emb_raw)

    model_version = args.model_version or str(v3_thresh.get("model_version", "v8"))
    base_cfg = {
        "schema_version": int(v3_thresh.get("schema_version", 7)),
        "model_version": model_version,
        "compat_id": "",
        "seq_len": int(v3_thresh["seq_len"]),
        "max_words": int(v3_thresh["max_words"]),
        "max_cands": int(v3_thresh["max_cands"]),
        "struct_feat_dim": int(v3_thresh["struct_feat_dim"]),
        "hidden_size": int(core.hidden_size),
        "early_exit_tau": float(v3_thresh["early_exit_tau"]),
        "early_exit_ov_max": float(v3_thresh["early_exit_ov_max"]),
        "languages": list(ALL_12),
    }
    compat_id = verify_mod.compute_compat_id(base_dir, base_cfg)
    base_cfg["compat_id"] = compat_id
    (base_dir / "base_config.json").write_text(json.dumps(base_cfg, indent=2) + "\n", encoding="utf-8")
    core_gz_mb = gz_bytes(core_emb_path) / (1024 * 1024)
    print(f"  emb_core.bin: vocab={core_emb_info['vocabCount']} | raw={len(core_emb_raw)/(1024*1024):.2f} MB | gz={core_gz_mb:.2f} MB | compat_id={compat_id}", flush=True)

    fp_bl = json.loads(args.fastpath_blocklist.read_text(encoding="utf-8"))
    aa_b = {k: {x.lower() for x in v} for k, v in fp_bl.get("aa_b", {}).items()}
    bl_active = {k: {x.lower() for x in v} for k, v in fp_bl.get("bl_active", {}).items()}

    emb_readers: dict[str, Emb4Reader] = {}
    matchers: dict[str, BinaryStage1Matcher] = {}
    lang_stats: dict[str, dict] = {}
    print("\nBuilding 12 delta language packs (delta emb.bin + stage1.bin + thresholds.json):", flush=True)
    for lang in ALL_12:
        ldir = langs_dir / lang
        ldir.mkdir(parents=True, exist_ok=True)

        lang_tids = lang_full_tids[lang]
        lang_id_set = set(lang_tids)
        delta_tids = sorted((lang_id_set - core_id_set) | {unk_id})
        pruned_rows = orig_to_pruned_np[np.asarray(delta_tids, dtype=np.int64)]
        emb_raw = compile_emb4_bytes(delta_tids, emb_weights_np[pruned_rows], unk_token_id=unk_id, block_size=32)
        emb_info = verify_emb4_bytes(emb_raw)
        emb_path = ldir / "emb.bin"
        emb_path.write_bytes(emb_raw)
        delta_reader = Emb4Reader(emb_raw)
        emb_readers[lang] = delta_reader

        # Verify bit-exact 0.0 diff vs single-table EMB4 on sampled core & delta tokens.
        full_rows = orig_to_pruned_np[np.asarray(lang_tids, dtype=np.int64)]
        single_reader = Emb4Reader(compile_emb4_bytes(lang_tids, emb_weights_np[full_rows], unk_token_id=unk_id, block_size=32))
        for probe_tid in lang_tids[:200] + lang_tids[-200:] + [999999]:
            v_single = single_reader.dequantize_token_list(probe_tid)
            v_split = delta_reader.dequantize_token_with_fallback_list(probe_tid, core_emb_reader)
            assert v_single == v_split, f"Core+delta mismatch on {lang} tid={probe_tid}"

        lex = json.loads((args.pruned_dir / f"lexicon_{lang}.json").read_text(encoding="utf-8"))
        lem = json.loads((args.pruned_dir / f"lemmas_{lang}.json").read_text(encoding="utf-8"))
        slice_bytes = compile_language_slice(
            lang=lang,
            lex=lex,
            lemmas=lem,
            aa_b=aa_b.get(lang, set()),
            bl_active=bl_active.get(lang, set()),
            flex_reversible_langs=FLEX_REVERSIBLE_LANGS,
        )
        s1_path = ldir / "stage1.bin"
        write_mwe1_bundle(s1_path, {lang: slice_bytes})
        reader = Mwe1Reader(s1_path)
        matchers[lang] = BinaryStage1Matcher(lang, reader.slice_for(lang))

        lc = v3_thresh["per_lang"][lang]
        l_thresh = {
            "schema_version": base_cfg["schema_version"],
            "lang": lang,
            "compat_id": compat_id,
            "s1_th": float(lc["s1_th"]),
            "ov_th": float(lc["ov_th"]),
            "use_ov": bool(lc["use_ov"]),
        }
        th_path = ldir / "thresholds.json"
        th_path.write_text(json.dumps(l_thresh, indent=2) + "\n", encoding="utf-8")

        oov_pct, extra_oov, tot_tok = measure_extra_oov_rate(lang, lang_id_set, keep_set, tok, args.eval_dir)
        e_gz = gz_bytes(emb_path)
        s_gz = gz_bytes(s1_path)
        t_gz = gz_bytes(th_path)
        lang_stats[lang] = {
            "vocabFull": len(lang_tids),
            "vocabCount": emb_info["vocabCount"],
            "embRawMb": round(len(emb_raw) / (1024 * 1024), 2),
            "embGzMb": round(e_gz / (1024 * 1024), 2),
            "stage1RawMb": round(s1_path.stat().st_size / (1024 * 1024), 2),
            "stage1GzMb": round(s_gz / (1024 * 1024), 2),
            "packGzMb": round((e_gz + s_gz + t_gz) / (1024 * 1024), 2),
            "extraOovPct": round(oov_pct, 3),
            "extraOovTokens": extra_oov,
            "checkedTokens": tot_tok,
        }
        st = lang_stats[lang]
        print(
            f"  {lang}: delta_vocab={st['vocabCount']:5d}/{st['vocabFull']:5d} | emb={st['embRawMb']:.2f}/{st['embGzMb']:.2f} MB | "
            f"s1={st['stage1RawMb']:.2f}/{st['stage1GzMb']:.2f} MB | total_gz={st['packGzMb']:.2f} MB | "
            f"extra_oov={st['extraOovPct']:.3f}% ({extra_oov}/{tot_tok})",
            flush=True,
        )

    # Parity check: PyTorch FP32 UnifiedMweV4 vs modular LiteRT (EMB4 + L0_L4_noemb_int8 + L4_L12_int8)
    parity_summary: dict = {}
    gold_out: dict[str, dict] = {}
    if not args.skip_eval:
        print("\nRunning FP32 vs modular LiteRT logit parity check on dev_gen...", flush=True)
    if args.skip_eval:
        base_gz = {
            "loNoEmbRawMb": round(lo_dst.stat().st_size / (1024 * 1024), 2),
            "loNoEmbGzMb": round(gz_bytes(lo_dst) / (1024 * 1024), 2),
            "hiRawMb": round(hi_dst.stat().st_size / (1024 * 1024), 2),
            "hiGzMb": round(gz_bytes(hi_dst) / (1024 * 1024), 2),
            "bpeRawMb": round(bpe_dst.stat().st_size / (1024 * 1024), 2),
            "bpeGzMb": round(gz_bytes(bpe_dst) / (1024 * 1024), 2),
            "embCoreRawMb": round(core_emb_path.stat().st_size / (1024 * 1024), 2),
            "embCoreGzMb": round(core_gz_mb, 2),
        }
        base_gz["totalBaseGzMb"] = round(base_gz["loNoEmbGzMb"] + base_gz["hiGzMb"] + base_gz["bpeGzMb"] + base_gz["embCoreGzMb"], 2)
        report = {"base": base_gz, "langs": lang_stats}
        (args.out_dir / "modular_eval_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Base pack gz total: {base_gz['totalBaseGzMb']:.2f} MB (lo={base_gz['loNoEmbGzMb']:.2f}, hi={base_gz['hiGzMb']:.2f}, bpe={base_gz['bpeGzMb']:.2f})")
        return 0

    lo = Interpreter(model_path=str(lo_dst))
    hi = Interpreter(model_path=str(hi_dst))
    lo.allocate_tensors()
    hi.allocate_tensors()
    lo_in, lo_out = verify_mod.map_inputs(lo), verify_mod.map_outputs(lo)
    hi_in, hi_out = verify_mod.map_inputs(hi), verify_mod.map_outputs(hi)

    dev_rows = [json.loads(line) for line in args.dev_jsonl.open(encoding="utf-8")]
    # Sample ~15 sentences per language (180 total) for balanced parity check.
    per_lang_seen: dict[str, int] = {l: 0 for l in ALL_12}
    parity_rows = []
    for r in dev_rows:
        lg = r.get("lang")
        if lg in per_lang_seen and per_lang_seen[lg] < 16 and r.get("candidates"):
            per_lang_seen[lg] += 1
            parity_rows.append(r)
        if all(v >= 16 for v in per_lang_seen.values()):
            break

    fp_c12, fp_c4, q_c12, q_c4, lo_lats, hi_lats = [], [], [], [], [], []
    with torch.no_grad():
        for idx_r, r in enumerate(parity_rows):
            lg = r["lang"]
            words = [str(fm) for fm in r["tokens"]][:MAX_WORDS]
            tids = [int(tid) for tid in r["token_ids"]][:MAX_WORDS]
            isp = [not any(ch.isalnum() or ch == "_" for ch in fm) for fm in words]
            input_ids, attn, spans, _ = tok.encode_words(words, tids)
            hits = [
                {
                    "token_ids": c["cand_tids"],
                    "tier": c["tier"],
                    "idiom_ratio": c.get("idiom_ratio", 0.0),
                    "is_basic_motion": c.get("is_basic_motion", False),
                    "is_slot_or_refl": c.get("is_slot_or_refl", False),
                    "is_blocked": bool(c.get("is_blocked", False)),
                    "is_fast_path": bool(c.get("is_fast_path", False)),
                }
                for c in r["candidates"]
            ]
            row_tmp = {
                "words": words, "token_ids": tids, "is_punct": isp,
                "input_ids": input_ids, "attention_mask": attn, "word_spans": spans,
            }
            tens, vh, _fp_hits = verify_mod.encode_tensors(row_tmp, hits)
            if not vh:
                continue
            t_args = [torch.from_numpy(a).long() if i < 2 else torch.from_numpy(a).float() for i, a in enumerate(tens)]
            out = core(*t_args)
            fp_c12.extend(out["cand_12"][0, : len(vh)].tolist())
            fp_c4.extend(out["cand_4"][0, : len(vh)].tolist())

            _h4, _t4, _p4, c4, _t12, _p12, c12, dt_lo, dt_hi = run_modular_sentence(
                lo, hi, lo_in, lo_out, hi_in, hi_out, emb_readers[lg], core_emb_reader, tens
            )
            q_c4.extend(c4[0, : len(vh)].tolist())
            q_c12.extend(c12[0, : len(vh)].tolist())
            if idx_r > 0:
                lo_lats.append(dt_lo)
                hi_lats.append(dt_hi)

    fp12_a, q12_a = np.asarray(fp_c12, np.float64), np.asarray(q_c12, np.float64)
    fp4_a, q4_a = np.asarray(fp_c4, np.float64), np.asarray(q_c4, np.float64)
    r12 = float(np.corrcoef(fp12_a, q12_a)[0, 1])
    r4 = float(np.corrcoef(fp4_a, q4_a)[0, 1])
    mae12 = float(np.mean(np.abs(fp12_a - q12_a)))
    tot_s = sorted(a + b for a, b in zip(lo_lats, hi_lats))
    lo_s, hi_s = sorted(lo_lats), sorted(hi_lats)
    parity_summary = {
        "samples": len(fp_c12),
        "pearson_r_12": round(r12, 5),
        "pearson_r_4": round(r4, 5),
        "mae_12": round(mae12, 4),
        "lo_p50_ms": round(lo_s[len(lo_s) // 2], 2),
        "hi_p50_ms": round(hi_s[len(hi_s) // 2], 2),
        "full_p50_ms": round(tot_s[len(tot_s) // 2], 2),
        "full_p95_ms": round(tot_s[min(len(tot_s) - 1, math.ceil(0.95 * len(tot_s)) - 1)], 2),
    }
    print("[PARITY]", parity_summary, flush=True)

    # 13-set Gold eval: shipped config with L4 early exit, plus apples-to-apples modeB vs R2 baseline.
    r2_gold = json.loads(args.r2_eval_json.read_text(encoding="utf-8")).get("gold", {})
    tau = float(base_cfg["early_exit_tau"])
    ov_max = float(base_cfg["early_exit_ov_max"])
    gold_out: dict[str, dict] = {}
    print("\n13-set Gold eval (shipped early-exit + apples-to-apples modeB vs R2 FP32):", flush=True)
    for eval_name, lang in GOLD_EVALS:
        p = resolve_eval_path(args.eval_dir, eval_name)
        if p is None:
            continue
        raw = json.loads(p.read_text(encoding="utf-8"))
        rows = list(raw.get("val", [])) + list(raw.get("test", []))
        if args.max_gold_rows > 0:
            rows = rows[: args.max_gold_rows]
        cfg = v3_thresh["per_lang"][lang]
        r2_m = r2_gold.get(eval_name, {}).get("modeB", {})
        r2_f1 = r2_m.get("f1")
        r2_th = float(r2_m.get("thresh", cfg["s1_th"]))
        bl_set = bl_active.get(lang, set())
        tp = fp = fn = 0
        tp_b12 = fp_b12 = fn_b12 = 0
        tp_bee = fp_bee = fn_bee = 0
        n_neural = n_exit = 0

        def decode_eval(tu, pu, cu, fp_hits, vh, kept, s1_th: float, use_ov: bool, ov_th: float) -> set[tuple[int, ...]]:
            pool = []
            s1_keys: set[tuple[int, ...]] = set()
            for h in fp_hits:
                if str(h.get("canonical", "")).lower() in bl_set:
                    continue
                s1_keys.add(tuple(sorted(h["token_ids"])))
                pool.append({"token_ids": h["token_ids"], "score": 100.0})
            for i, h in enumerate(vh):
                if str(h.get("canonical", "")).lower() in bl_set:
                    continue
                s1_keys.add(tuple(sorted(h["token_ids"])))
                sc = float(cu[0, i])
                if sc >= s1_th:
                    pool.append({"token_ids": h["token_ids"], "score": sc})
            if use_ov:
                n = len(kept)
                tp_p = verify_mod.sigmoid(tu[0, :n, 0]).tolist()
                pp_p = verify_mod.sigmoid(pu[0, :n, :n]).tolist()
                for sp in verify_mod.decode_fixed_phrases(tp_p, pp_p, kept, 0.5, 0.5):
                    tup = tuple(sorted(sp))
                    if tup in s1_keys:
                        continue
                    wis = [kept.index(x) for x in sp if x in kept]
                    sc = float(np.mean([tu[0, w, 0] for w in wis])) if wis else 0.0
                    if sc >= ov_th:
                        pool.append({"token_ids": sp, "score": sc})
            return {tuple(sorted(c["token_ids"])) for c in verify_mod.dedup_by_score(pool)}

        for r in rows:
            td = r["tokens"][:MAX_WORDS]
            ti = [int(t["id"]) for t in td]
            words = [str(t["form"]) for t in td]
            isp = [bool(t["isPunct"]) for t in td]
            ts = set(ti)
            golds = (
                {tuple(sorted(int(x) for x in mw["tokenIds"] if int(x) in ts)) for mw in r["mwes"]}
                if "mwes" in r
                else {tuple(sorted(int(x) for x in ph["tokens"] if int(x) in ts)) for ph in r.get("phrases", []) if ph.get("type") != "name"}
            )
            golds = {g for g in golds if len(g) >= 2}
            s1_hits = [h for h in matchers[lang].match_tokens(td) if len(h["token_ids"]) >= 2]
            input_ids, attn, spans, kept = tok.encode_words(words, ti)
            row_tmp = {
                "words": words, "token_ids": ti, "is_punct": isp,
                "input_ids": input_ids, "attention_mask": attn, "word_spans": spans,
            }
            tens, vh, fp_hits = verify_mod.encode_tensors(row_tmp, s1_hits)
            _h4, t4, p4, c4, t12, p12, c12, _, _ = run_modular_sentence(
                lo, hi, lo_in, lo_out, hi_in, hi_out, emb_readers[lang], core_emb_reader, tens
            )
            s1_w = set()
            for h in vh:
                s1_w.update(h["_wis"])
            for h in fp_hits:
                s1_w.update(h["_wis"])
            non_s1 = [float(verify_mod.sigmoid(t4[0, wi, 0])) for wi in range(len(kept)) if wi not in s1_w]
            max_non_s1 = max(non_s1) if non_s1 else 0.0
            c4_ok = all(abs(float(c4[0, i])) >= tau for i in range(len(vh)))
            do_exit = c4_ok and ((not cfg["use_ov"]) or (max_non_s1 < ov_max))
            # modeB always enables open-vocab decoding, so its early exit must guard ov_max.
            do_exit_b = c4_ok and (max_non_s1 < ov_max)
            if vh or cfg["use_ov"]:
                n_neural += 1
                if do_exit:
                    n_exit += 1
            te, pe, ce = (t4, p4, c4) if do_exit else (t12, p12, c12)
            te_b, pe_b, ce_b = (t4, p4, c4) if do_exit_b else (t12, p12, c12)

            if not vh and not cfg["use_ov"]:
                preds = decode_eval(t12, p12, c12, fp_hits, vh, kept, float(cfg["s1_th"]), False, 3.5)
            else:
                preds = decode_eval(te, pe, ce, fp_hits, vh, kept, float(cfg["s1_th"]), bool(cfg["use_ov"]), float(cfg["ov_th"]))
            tp += len(preds & golds)
            fp += len(preds - golds)
            fn += len(golds - preds)

            # Apples-to-apples modeB at R2 threshold (use_ov=True, ov_th=max(r2_th, 2.5)).
            preds_b12 = decode_eval(t12, p12, c12, fp_hits, vh, kept, r2_th, True, max(r2_th, 2.5))
            tp_b12 += len(preds_b12 & golds)
            fp_b12 += len(preds_b12 - golds)
            fn_b12 += len(golds - preds_b12)

            preds_bee = decode_eval(te_b, pe_b, ce_b, fp_hits, vh, kept, r2_th, True, max(r2_th, 2.5))
            tp_bee += len(preds_bee & golds)
            fp_bee += len(preds_bee - golds)
            fn_bee += len(golds - preds_bee)

        m = prf(tp, fp, fn)
        m["early_exit_pct"] = round(n_exit * 100.0 / max(1, n_neural), 1)
        mb12 = prf(tp_b12, fp_b12, fn_b12)
        mbee = prf(tp_bee, fp_bee, fn_bee)
        f1_pct = round(m["f1"] * 100.0, 2)
        f1_b12_pct = round(mb12["f1"] * 100.0, 2)
        f1_bee_pct = round(mbee["f1"] * 100.0, 2)
        delta_b12 = round(f1_b12_pct - r2_f1, 2) if r2_f1 is not None else None
        delta_bee = round(f1_bee_pct - r2_f1, 2) if r2_f1 is not None else None
        gold_out[eval_name] = {
            "lang": lang,
            "modular_v4": m,
            "f1_pct": f1_pct,
            "r2_f1": r2_f1,
            "delta_f1_pct": round(f1_pct - r2_f1, 2) if r2_f1 is not None else None,
            "r2_modeB_apples_to_apples": {
                "r2_thresh": r2_th,
                "r2_f1_pct": r2_f1,
                "f1_l12_pct": f1_b12_pct,
                "f1_ee_pct": f1_bee_pct,
                "delta_l12_pp": delta_b12,
                "delta_ee_pp": delta_bee,
            },
        }
        print(
            f"  {eval_name:12s} ({lang}): ship_EE P={m['p']:.4f} R={m['r']:.4f} F1={f1_pct:5.2f}% (ee={m['early_exit_pct']:.1f}%) "
            f"| modeB@r2_th L12={f1_b12_pct:5.2f}% ({delta_b12:+.2f}pp) EE={f1_bee_pct:5.2f}% ({delta_bee:+.2f}pp) vs R2={r2_f1}%",
            flush=True,
        )

    base_gz = {
        "loNoEmbRawMb": round(lo_dst.stat().st_size / (1024 * 1024), 2),
        "loNoEmbGzMb": round(gz_bytes(lo_dst) / (1024 * 1024), 2),
        "hiRawMb": round(hi_dst.stat().st_size / (1024 * 1024), 2),
        "hiGzMb": round(gz_bytes(hi_dst) / (1024 * 1024), 2),
        "bpeRawMb": round(bpe_dst.stat().st_size / (1024 * 1024), 2),
        "bpeGzMb": round(gz_bytes(bpe_dst) / (1024 * 1024), 2),
        "embCoreRawMb": round(core_emb_path.stat().st_size / (1024 * 1024), 2),
        "embCoreGzMb": round(core_gz_mb, 2),
    }
    base_gz["totalBaseGzMb"] = round(
        base_gz["loNoEmbGzMb"] + base_gz["hiGzMb"] + base_gz["bpeGzMb"] + base_gz["embCoreGzMb"],
        2,
    )

    report = {
        "base": base_gz,
        "langs": lang_stats,
        "parity": parity_summary,
        "gold_modeB": gold_out,
    }
    (args.out_dir / "modular_eval_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\nSaved report to", args.out_dir / "modular_eval_report.json")
    print(f"Base pack gz total: {base_gz['totalBaseGzMb']:.2f} MB (lo={base_gz['loNoEmbGzMb']:.2f}, hi={base_gz['hiGzMb']:.2f}, bpe={base_gz['bpeGzMb']:.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
