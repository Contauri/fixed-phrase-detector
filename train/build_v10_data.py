#!/usr/bin/env python3
"""Build v10 training and dev JSONLs: v9 Stage 1 re-matching, semicolon clause aug, target-centered window aug, and MPS hard-example mining."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(REPO_ROOT / "tool"))

from model_v4 import MAX_CANDS, MAX_WORDS, UnifiedMweV4  # noqa: E402
from stage1_binary import Mwe1Reader  # noqa: E402
from stage1_matcher import BinaryStage1Matcher, split_semicolon_clauses  # noqa: E402
from train_v4 import SentenceDataset, collate_fn, encode_sentence_v4  # noqa: E402

vrp = __import__("verify-release-pack")
ALL_12 = vrp.ALL_12


def row_to_tokens(row: dict) -> list[dict]:
    return [
        {
            "id": int(tid),
            "form": str(fm),
            "isPunct": not any(ch.isalnum() or ch == "_" for ch in str(fm)),
        }
        for tid, fm in zip(row["token_ids"], row["tokens"])
    ]


def rematch_row_with_v9(row: dict, matcher: BinaryStage1Matcher, stats: Counter) -> dict:
    r = copy.deepcopy(row)
    toks = row_to_tokens(r)
    tid_set = {int(t["id"]) for t in toks}
    hits = [h for h in matcher.match_tokens(toks) if len(h["token_ids"]) >= 2 and not h["is_blocked"]]
    hit_by_span = {tuple(sorted(int(x) for x in h["token_ids"] if int(x) in tid_set)): h for h in hits}
    hit_sets = [set(sp) for sp in hit_by_span]

    cands = list(r.get("candidates", []))
    seen_spans: set[tuple[int, ...]] = set()
    for c in cands:
        sp = tuple(sorted(int(x) for x in c["cand_tids"] if int(x) in tid_set))
        seen_spans.add(sp)
        h = hit_by_span.get(sp)
        if h is not None:
            c["tier"] = str(h["tier"])
            c["idiom_ratio"] = float(h["idiom_ratio"])
            c["is_basic_motion"] = bool(h["is_basic_motion"])
            c["is_slot_or_refl"] = bool(h["is_slot_or_refl"])
            c["is_contained_in_longer_hit"] = any(set(sp) < other for other in hit_sets)
            stats["refreshed_cands"] += 1

    fixed_spans = {tuple(sorted(int(x) for x in sp if int(x) in tid_set)) for sp in r.get("fixed_spans", [])}
    fixed_spans = {sp for sp in fixed_spans if len(sp) >= 2}

    for sp, h in hit_by_span.items():
        if sp in seen_spans or len(sp) < 2:
            continue
        if sp not in fixed_spans:
            # Never treat unlabeled Stage 1 hits as negatives (parseme_gold leaves non-verbal idioms unlabeled).
            continue
        is_disc, is_cf, gap_len = vrp.compute_span_geom(toks, list(sp))
        is_cont = any(set(sp) < other for other in hit_sets)
        cands.append({
            "cand_tids": list(sp),
            "tier": str(h["tier"]),
            "canonical": str(h["canonical"]),
            "is_disc": bool(is_disc),
            "is_clause_final": bool(is_cf),
            "gap_len": int(gap_len),
            "idiom_ratio": float(h["idiom_ratio"]),
            "is_basic_motion": bool(h["is_basic_motion"]),
            "is_slot_or_refl": bool(h["is_slot_or_refl"]),
            "is_contained_in_longer_hit": bool(is_cont),
            "label": 1.0,
            "hard_label": 1,
            "weight": 1.5,
            "neg_kind": "v9_stage1_pos",
        })
        seen_spans.add(sp)
        stats["added_v9_pos"] += 1

    r["candidates"] = cands
    if r.get("source_kind") == "counterfactual_v4":
        for c in r["candidates"]:
            if float(c.get("weight", 1.0)) < 1.5:
                c["weight"] = 1.5
                stats["boosted_cf_cands"] += 1
    return r


def slice_row_to_tids(row: dict, keep_tokens: list[dict], source_kind: str, suffix: str) -> dict | None:
    keep_ids = {int(t["id"]) for t in keep_tokens}
    if len(keep_tokens) < 2:
        return None
    kept_cands = []
    for c in row.get("candidates", []):
        ct = [int(x) for x in c["cand_tids"]]
        if len(ct) >= 2 and all(x in keep_ids for x in ct):
            cc = copy.deepcopy(c)
            _, is_cf, gap_len = vrp.compute_span_geom(keep_tokens, ct)
            cc["is_clause_final"] = bool(is_cf)
            cc["gap_len"] = int(gap_len)
            kept_cands.append(cc)
    if not kept_cands:
        return None
    return {
        "sent_id": f"{row.get('sent_id', 'row')}_{suffix}",
        "lang": row["lang"],
        "source_kind": source_kind,
        "tokens": [str(t["form"]) for t in keep_tokens],
        "token_ids": [int(t["id"]) for t in keep_tokens],
        "open_supervised": bool(row.get("open_supervised", False)),
        "fixed_spans": [sp for sp in row.get("fixed_spans", []) if len(sp) >= 2 and all(int(x) in keep_ids for x in sp)],
        "masked_spans": [sp for sp in row.get("masked_spans", []) if len(sp) >= 1 and all(int(x) in keep_ids for x in sp)],
        "name_spans": [sp for sp in row.get("name_spans", []) if len(sp) >= 1 and all(int(x) in keep_ids for x in sp)],
        "has_name_labels": bool(row.get("has_name_labels", False)),
        "neg_weight": float(row.get("neg_weight", 1.0)),
        "candidates": kept_cands,
    }


def make_augmentations(row: dict, stats: Counter) -> list[dict]:
    out: list[dict] = []
    toks = row_to_tokens(row)
    # 1) Semicolon clause augmentation
    if any(t["isPunct"] and ";" in str(t["form"]) for t in toks):
        clauses = split_semicolon_clauses(toks)
        if len(clauses) >= 2:
            for ci, cl in enumerate(clauses):
                aug = slice_row_to_tids(row, cl, "v10_clause_aug", f"cl{ci}")
                if aug is not None:
                    out.append(aug)
                    stats["clause_aug_rows"] += 1

    # 2) Target-centered 48-word window augmentation for long sentences with late candidates/spans
    if len(toks) > 40:
        idx_by_tid = {int(t["id"]): i for i, t in enumerate(toks)}
        late_centers: list[int] = []
        for c in row.get("candidates", []):
            wis = [idx_by_tid[int(x)] for x in c["cand_tids"] if int(x) in idx_by_tid]
            if wis and max(wis) >= 24:
                late_centers.append((min(wis) + max(wis)) // 2)
        for sp in row.get("fixed_spans", []):
            wis = [idx_by_tid[int(x)] for x in sp if int(x) in idx_by_tid]
            if wis and max(wis) >= 24:
                late_centers.append((min(wis) + max(wis)) // 2)
        if late_centers:
            center = late_centers[0]
            win_len = min(MAX_WORDS, len(toks))
            start = max(0, min(center - win_len // 2, len(toks) - win_len))
            end = start + win_len
            if start > 0:
                aug = slice_row_to_tids(row, toks[start:end], "v10_window_aug", f"w{start}")
                if aug is not None:
                    out.append(aug)
                    stats["window_aug_rows"] += 1
    return out


def mine_hard_examples(train_rows: list[dict], ckpt_path: Path, model_id: str, stats: Counter) -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Mining hard examples on {device} using {ckpt_path}...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = UnifiedMweV4(
        ckpt["model_id"],
        keep_ids=ckpt["keep_ids"],
        num_layers=int(ckpt["num_layers"]),
        exit_layer=int(ckpt["exit_layer"]),
        emb_rank=int(ckpt["emb_rank"]),
        unk_orig_id=int(ckpt["unk_orig_id"]),
        attn_impl="eager",
        dropout=0.0,
        local_files_only=True,
        init_svd=False,
        export_mode=False,
    ).to(device)
    model.load_state_dict({k: v.to(device) for k, v in ckpt["state_dict"].items()})
    model.eval()

    encoded = []
    meta: list[tuple[int, list[int]]] = []
    for ri, row in enumerate(train_rows):
        if not row.get("candidates"):
            continue
        toks_w = row["tokens"][:MAX_WORDS]
        tids_w = [int(x) for x in row["token_ids"][:MAX_WORDS]]
        tid_set = set(tids_w)
        # Replicate encode_sentence_v4's candidate slot order (skip <2 valid words, cap MAX_CANDS)
        enc = encode_sentence_v4(row, tok)
        if enc is None:
            continue
        kept_c_indices: list[int] = []
        valid_wis_set = {i for i in range(len(toks_w)) if enc["word_valid"][i] > 0}
        tid_to_wi = {tid: wi for wi, tid in enumerate(tids_w)}
        for c_idx, c in enumerate(row["candidates"]):
            if len(kept_c_indices) >= MAX_CANDS:
                break
            wis = {tid_to_wi[int(x)] for x in c["cand_tids"] if int(x) in tid_set and tid_to_wi[int(x)] in valid_wis_set}
            if len(wis) >= 2:
                kept_c_indices.append(c_idx)
        if not kept_c_indices:
            continue
        encoded.append(enc)
        meta.append((ri, kept_c_indices))

    loader = DataLoader(SentenceDataset(encoded), batch_size=128, shuffle=False, collate_fn=collate_fn)
    offset = 0
    t0 = time.perf_counter()
    with torch.no_grad():
        for batch in loader:
            out = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
                batch["word_pool_matrix"].to(device),
                batch["word_valid"].to(device),
                batch["cand_mean_mask"].to(device),
                batch["cand_start_mask"].to(device),
                batch["cand_end_mask"].to(device),
                batch["cand_ctx_mask"].to(device),
                batch["cand_tok_bin"].to(device),
                batch["cand_struct"].to(device),
            )
            c12 = out["cand_12"].cpu().numpy()
            bsz = c12.shape[0]
            for bi in range(bsz):
                ri, c_idxs = meta[offset + bi]
                cands = train_rows[ri]["candidates"]
                for slot, c_idx in enumerate(c_idxs):
                    c = cands[c_idx]
                    hard = int(c.get("hard_label", 1 if float(c["label"]) >= 0.5 else 0))
                    logit = float(c12[bi, slot])
                    w = float(c.get("weight", 1.0))
                    if hard == 0 and c.get("neg_kind") != "boundary_hard" and logit > 1.0:
                        c["weight"] = min(2.5, round(w * 1.5, 4))
                        stats["hard_mined_fp"] += 1
                    elif hard == 1 and logit < 0.5:
                        c["weight"] = min(2.5, round(w * 1.5, 4))
                        stats["hard_mined_fn"] += 1
            offset += bsz
    print(f"Hard-mining finished in {time.perf_counter() - t0:.1f}s (FP={stats['hard_mined_fp']}, FN={stats['hard_mined_fn']})", flush=True)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build v10 training and dev JSONLs")
    parser.add_argument("--train-in", required=True, type=Path)
    parser.add_argument("--dev-gen-in", required=True, type=Path)
    parser.add_argument("--dev-sonnet-in", required=True, type=Path)
    parser.add_argument("--v9-langs-dir", required=True, type=Path)
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--model-id", default="jhu-clsp/mmBERT-small")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    matchers = {
        lang: BinaryStage1Matcher(lang, Mwe1Reader(args.v9_langs_dir / lang / "stage1.bin").slice_for(lang))
        for lang in ALL_12
    }

    stats: Counter = Counter()
    train_rows: list[dict] = []
    with args.train_in.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            raw = json.loads(line)
            rem = rematch_row_with_v9(raw, matchers[raw["lang"]], stats)
            train_rows.append(rem)
            train_rows.extend(make_augmentations(rem, stats))
    stats["train_rows_in"] = sum(1 for line in args.train_in.open(encoding="utf-8") if line.strip())
    stats["train_rows_out"] = len(train_rows)

    mine_hard_examples(train_rows, args.ckpt, args.model_id, stats)

    dev_stats: Counter = Counter()
    dev_gen_rows = [rematch_row_with_v9(json.loads(line), matchers[json.loads(line)["lang"]], dev_stats) for line in args.dev_gen_in.open(encoding="utf-8") if line.strip()]
    dev_son_rows = [rematch_row_with_v9(json.loads(line), matchers[json.loads(line)["lang"]], dev_stats) for line in args.dev_sonnet_in.open(encoding="utf-8") if line.strip()]

    write_jsonl(args.out_dir / "train_12lang_v10.jsonl", train_rows)
    write_jsonl(args.out_dir / "dev_gen_12lang_v10.jsonl", dev_gen_rows)
    write_jsonl(args.out_dir / "dev_sonnet_12lang_v10.jsonl", dev_son_rows)

    report = {
        "train": dict(stats),
        "dev": dict(dev_stats),
        "dev_gen_rows": len(dev_gen_rows),
        "dev_sonnet_rows": len(dev_son_rows),
    }
    (args.out_dir / "build_v10_stats.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
