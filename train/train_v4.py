#!/usr/bin/env python3
"""Train or warm-start fine-tune the 12-language UnifiedMweV4 encoder with L4 early-exit self-distillation."""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from model_v4 import (  # noqa: E402
    MAX_CANDS,
    MAX_WORDS,
    SEQ_LEN,
    STRUCT_FEAT_DIM,
    UnifiedMweV4,
    build_struct_feats_v4,
    set_qat_mode,
)

ALL_12 = ("en", "es", "ca", "fr", "de", "it", "pt", "nl", "pl", "sv", "ru", "uk")


def resolve_device(choice: str) -> torch.device:
    if choice == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(choice)


def compute_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    n = len(labels)
    if n == 0 or labels.sum() == 0 or labels.sum() == n:
        return {"roc_auc": 0.0, "pr_auc": 0.0, "best_f1": 0.0, "r_at_p95": 0.0}
    order = np.argsort(scores)
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(1, n + 1, dtype=np.float64)
    pos = labels == 1
    n_pos = float(pos.sum())
    n_neg = float(n - n_pos)
    roc_auc = (ranks[pos].sum() - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)
    desc = np.argsort(-scores)
    ys = labels[desc]
    tp = np.cumsum(ys)
    fp = np.cumsum(1.0 - ys)
    prec = tp / np.maximum(tp + fp, 1.0)
    rec = tp / n_pos
    pr_auc = float(np.sum(prec * ys) / n_pos)
    f1 = 2.0 * prec * rec / np.maximum(prec + rec, 1e-8)
    r95 = float(rec[prec >= 0.95].max()) if (prec >= 0.95).any() else 0.0
    return {
        "roc_auc": round(float(roc_auc), 4),
        "pr_auc": round(pr_auc, 4),
        "best_f1": round(float(f1.max()), 4),
        "r_at_p95": round(r95, 4),
    }


def encode_sentence_v4(row: dict, tokenizer) -> dict | None:
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    cls_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
    sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id

    toks = row["tokens"][:MAX_WORDS]
    tids = [int(x) for x in row["token_ids"][:MAX_WORDS]]
    n_words = len(toks)
    if n_words < 2:
        return None
    tid_to_wi = {tid: wi for wi, tid in enumerate(tids)}

    input_ids = [int(cls_id)] if cls_id is not None else []
    wpm = np.zeros((MAX_WORDS, SEQ_LEN), dtype=np.float32)
    word_valid = np.zeros((MAX_WORDS,), dtype=np.float32)
    for wi, form in enumerate(toks):
        subs = tokenizer.encode(str(form), add_special_tokens=False)
        if not subs:
            subs = [int(tokenizer.unk_token_id or 0)]
        start_s = len(input_ids)
        for s_id in subs:
            if len(input_ids) >= SEQ_LEN - 1:
                break
            input_ids.append(int(s_id))
        end_s = len(input_ids)
        if end_s > start_s:
            wpm[wi, start_s:end_s] = 1.0 / (end_s - start_s)
            word_valid[wi] = 1.0
        if len(input_ids) >= SEQ_LEN - 1:
            break

    if sep_id is not None and len(input_ids) < SEQ_LEN:
        input_ids.append(int(sep_id))
    attn_len = len(input_ids)
    attn_mask = [1] * attn_len + [0] * (SEQ_LEN - attn_len)
    if len(input_ids) < SEQ_LEN:
        input_ids.extend([int(pad_id)] * (SEQ_LEN - len(input_ids)))

    cand_mean_mask = np.zeros((MAX_CANDS, MAX_WORDS), dtype=np.float32)
    cand_start_mask = np.zeros((MAX_CANDS, MAX_WORDS), dtype=np.float32)
    cand_end_mask = np.zeros((MAX_CANDS, MAX_WORDS), dtype=np.float32)
    cand_ctx_mask = np.zeros((MAX_CANDS, MAX_WORDS), dtype=np.float32)
    cand_tok_bin = np.zeros((MAX_CANDS, MAX_WORDS), dtype=np.float32)
    cand_struct = np.zeros((MAX_CANDS, STRUCT_FEAT_DIM), dtype=np.float32)
    cand_label = np.zeros((MAX_CANDS,), dtype=np.float32)
    cand_hard = np.zeros((MAX_CANDS,), dtype=np.float32)
    cand_weight = np.zeros((MAX_CANDS,), dtype=np.float32)
    cand_valid = np.zeros((MAX_CANDS,), dtype=np.float32)

    ci = 0
    for c in row.get("candidates", []):
        if ci >= MAX_CANDS:
            break
        wis = sorted({tid_to_wi[int(x)] for x in c["cand_tids"] if int(x) in tid_to_wi and word_valid[tid_to_wi[int(x)]] > 0})
        if len(wis) < 2:
            continue
        inv = 1.0 / len(wis)
        for wi in wis:
            cand_mean_mask[ci, wi] = inv
            cand_tok_bin[ci, wi] = 1.0
        cand_start_mask[ci, wis[0]] = 1.0
        cand_end_mask[ci, wis[-1]] = 1.0
        wis_set = set(wis)
        ctx_wis = [wi for wi in range(n_words) if word_valid[wi] > 0 and wi not in wis_set]
        if ctx_wis:
            cinv = 1.0 / len(ctx_wis)
            for wi in ctx_wis:
                cand_ctx_mask[ci, wi] = cinv
        cand_struct[ci] = np.asarray(
            build_struct_feats_v4(
                str(c["tier"]),
                bool(c["is_disc"]),
                bool(c["is_clause_final"]),
                int(c["gap_len"]),
                len(wis),
                float(c.get("idiom_ratio", 0.0)),
                bool(c.get("is_basic_motion", False)),
                bool(c.get("is_slot_or_refl", False)),
                bool(c.get("is_contained_in_longer_hit", False)),
            ),
            dtype=np.float32,
        )
        cand_label[ci] = float(c["label"])
        cand_hard[ci] = float(c.get("hard_label", 1 if c["label"] >= 0.5 else 0))
        cand_weight[ci] = float(c["weight"])
        cand_valid[ci] = 1.0
        ci += 1

    open_sup = bool(row.get("open_supervised", False))
    ft_t = np.zeros((MAX_WORDS,), dtype=np.float32)
    ft_w = np.zeros((MAX_WORDS,), dtype=np.float32)
    nt_t = np.zeros((MAX_WORDS,), dtype=np.float32)
    nt_w = np.zeros((MAX_WORDS,), dtype=np.float32)
    pt_t = np.zeros((MAX_WORDS, MAX_WORDS), dtype=np.float32)
    pt_w = np.zeros((MAX_WORDS, MAX_WORDS), dtype=np.float32)
    neg_w = float(row.get("neg_weight", 1.0))

    if open_sup:
        ft_w[:n_words] = word_valid[:n_words]
        for wi in range(n_words):
            for wj in range(wi + 1, n_words):
                if word_valid[wi] > 0 and word_valid[wj] > 0:
                    pt_w[wi, wj] = 1.0
                    pt_w[wj, wi] = 1.0
        for sp in row.get("fixed_spans", []):
            wis = sorted({tid_to_wi[int(x)] for x in sp if int(x) in tid_to_wi and word_valid[tid_to_wi[int(x)]] > 0})
            if len(wis) >= 2:
                for wi in wis:
                    ft_t[wi] = 1.0
                for a_i in range(len(wis)):
                    for b_i in range(a_i + 1, len(wis)):
                        pt_t[wis[a_i], wis[b_i]] = 1.0
                        pt_t[wis[b_i], wis[a_i]] = 1.0
        for sp in row.get("masked_spans", []):
            wis = sorted({tid_to_wi[int(x)] for x in sp if int(x) in tid_to_wi})
            for wi in wis:
                if ft_t[wi] < 0.5:
                    ft_w[wi] = 0.0
            for a_i in range(len(wis)):
                for b_i in range(a_i + 1, len(wis)):
                    if pt_t[wis[a_i], wis[b_i]] < 0.5:
                        pt_w[wis[a_i], wis[b_i]] = 0.0
                        pt_w[wis[b_i], wis[a_i]] = 0.0
        if row.get("has_name_labels", False):
            nt_w[:n_words] = word_valid[:n_words]
            for sp in row.get("name_spans", []):
                for x in sp:
                    wi = tid_to_wi.get(int(x))
                    if wi is not None and word_valid[wi] > 0:
                        nt_t[wi] = 1.0

    return {
        "input_ids": np.asarray(input_ids, dtype=np.int64),
        "attention_mask": np.asarray(attn_mask, dtype=np.int64),
        "word_pool_matrix": wpm,
        "word_valid": word_valid,
        "cand_mean_mask": cand_mean_mask,
        "cand_start_mask": cand_start_mask,
        "cand_end_mask": cand_end_mask,
        "cand_ctx_mask": cand_ctx_mask,
        "cand_tok_bin": cand_tok_bin,
        "cand_struct": cand_struct,
        "cand_label": cand_label,
        "cand_hard": cand_hard,
        "cand_weight": cand_weight,
        "cand_valid": cand_valid,
        "ft_t": ft_t,
        "ft_w": ft_w,
        "nt_t": nt_t,
        "nt_w": nt_w,
        "pt_t": pt_t,
        "pt_w": pt_w,
        "neg_w": np.float32(neg_w),
        "lang": str(row["lang"]),
        "source_kind": str(row.get("source_kind", "")),
    }


class SentenceDataset(Dataset):
    def __init__(self, items: list[dict]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        return self.items[idx]


def collate_fn(batch: list[dict]) -> dict:
    keys = [k for k in batch[0] if k not in ("lang", "source_kind")]
    out = {k: torch.from_numpy(np.stack([b[k] for b in batch], axis=0)) for k in keys}
    out["lang"] = [b["lang"] for b in batch]
    out["source_kind"] = [b["source_kind"] for b in batch]
    return out


def verifier_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    eff_w = weights * valid
    denom = eff_w.sum()
    if denom.item() <= 0:
        return torch.zeros((), device=logits.device)
    bce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    return (bce * eff_w).sum() / denom.clamp(min=1.0)


def open_compute_loss(
    tok_logits: torch.Tensor,
    pair_logits: torch.Tensor,
    fixed_tok_target: torch.Tensor,
    fixed_tok_weight: torch.Tensor,
    name_tok_target: torch.Tensor,
    name_tok_weight: torch.Tensor,
    pair_target: torch.Tensor,
    pair_weight: torch.Tensor,
    fixed_pos_weight: float = 2.0,
    pair_pos_weight: float = 4.0,
    name_loss_scale: float = 0.25,
    example_neg_weight: torch.Tensor | None = None,
    inter_phrase_neg_weight: float = 4.0,
) -> torch.Tensor:
    if example_neg_weight is not None:
        neg_w_tok = example_neg_weight.unsqueeze(1)
        eff_tok_w = fixed_tok_weight * torch.where(fixed_tok_target > 0.5, torch.ones_like(fixed_tok_target), neg_w_tok)
        neg_w_pair = example_neg_weight.unsqueeze(1).unsqueeze(2)
        eff_pair_neg_w = pair_weight * torch.where(pair_target > 0.5, torch.ones_like(pair_target), neg_w_pair)
    else:
        eff_tok_w = fixed_tok_weight
        eff_pair_neg_w = pair_weight

    if inter_phrase_neg_weight != 1.0:
        both_fixed = (fixed_tok_target > 0.5).unsqueeze(2) & (fixed_tok_target > 0.5).unsqueeze(1)
        inter_phrase_neg = both_fixed & (pair_target < 0.5)
        eff_pair_neg_w = eff_pair_neg_w * torch.where(
            inter_phrase_neg,
            torch.full_like(eff_pair_neg_w, inter_phrase_neg_weight),
            torch.ones_like(eff_pair_neg_w),
        )

    fixed_logits = tok_logits[:, :, 0]
    pw_tok = torch.tensor(fixed_pos_weight, device=fixed_logits.device)
    tok_bce = F.binary_cross_entropy_with_logits(fixed_logits, fixed_tok_target, reduction="none", pos_weight=pw_tok)
    tok_loss = (tok_bce * eff_tok_w).sum() / eff_tok_w.sum().clamp(min=1.0)

    w_len = pair_logits.size(1)
    triu = torch.triu(torch.ones((w_len, w_len), dtype=torch.bool, device=pair_logits.device), diagonal=1).unsqueeze(0)
    eff_pair_w = eff_pair_neg_w * triu.float()
    pw_pair = torch.tensor(pair_pos_weight, device=pair_logits.device)
    pair_bce = F.binary_cross_entropy_with_logits(pair_logits, pair_target, reduction="none", pos_weight=pw_pair)
    pair_loss = (pair_bce * eff_pair_w).sum() / eff_pair_w.sum().clamp(min=1.0)

    name_bce = F.binary_cross_entropy_with_logits(tok_logits[:, :, 1], name_tok_target, reduction="none")
    name_denom = name_tok_weight.sum()
    if name_denom.item() > 0:
        name_loss = (name_bce * name_tok_weight).sum() / name_denom
    else:
        name_loss = torch.zeros((), device=tok_logits.device)

    return tok_loss + pair_loss + name_loss_scale * name_loss


def open_loss_safe(tok_logits: torch.Tensor, pair_logits: torch.Tensor, batch: dict, device: torch.device) -> torch.Tensor:
    ft_w = batch["ft_w"].to(device)
    if ft_w.sum().item() <= 0:
        return torch.zeros((), device=device)
    return open_compute_loss(
        tok_logits,
        pair_logits,
        batch["ft_t"].to(device),
        ft_w,
        batch["nt_t"].to(device),
        batch["nt_w"].to(device),
        batch["pt_t"].to(device),
        batch["pt_w"].to(device),
        example_neg_weight=batch["neg_w"].to(device),
    )


def evaluate_12(
    model: UnifiedMweV4,
    loader: DataLoader,
    device: torch.device,
    langs_eval: tuple[str, ...],
) -> tuple[float, float, dict, dict]:
    model.eval()
    ys12, ss12, ys4, ss4, ls = [], [], [], [], []
    ft_ys, ft_ss = [], []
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
            c4 = out["cand_4"].cpu().numpy()
            ch = batch["cand_hard"].numpy()
            cv = batch["cand_valid"].numpy()
            for bi, lang in enumerate(batch["lang"]):
                for ci in range(MAX_CANDS):
                    if cv[bi, ci] > 0.5:
                        ys12.append(ch[bi, ci])
                        ss12.append(c12[bi, ci])
                        ys4.append(ch[bi, ci])
                        ss4.append(c4[bi, ci])
                        ls.append(lang)
            fw = batch["ft_w"].numpy()
            if fw.sum() > 0:
                ft = batch["ft_t"].numpy()
                fs = out["tok_12"][:, :, 0].cpu().numpy()
                m = fw > 0.5
                ft_ys.extend(ft[m].tolist())
                ft_ss.extend(fs[m].tolist())
    ya = np.asarray(ys12, np.float64)
    sa = np.asarray(ss12, np.float64)
    s4a = np.asarray(ss4, np.float64)
    la = np.asarray(ls)
    pl12, pl4, sc12, sc4 = {}, {}, [], []
    for lg in langs_eval:
        mask = la == lg
        if mask.sum() == 0:
            continue
        m12 = compute_metrics(ya[mask], sa[mask])
        m4 = compute_metrics(ya[mask], s4a[mask])
        pl12[lg] = m12
        pl4[lg] = m4
        sc12.append(0.5 * m12["pr_auc"] + 0.5 * m12["best_f1"])
        sc4.append(0.5 * m4["pr_auc"] + 0.5 * m4["best_f1"])
    open_m = compute_metrics(np.asarray(ft_ys, np.float64), np.asarray(ft_ss, np.float64)) if ft_ys else {"pr_auc": 0.0, "best_f1": 0.0}
    return float(sum(sc12) / max(1, len(sc12))), float(sum(sc4) / max(1, len(sc4))), pl12, {"l4": pl4, "open_tok": open_m}


def blend_sd(sd_a: dict, sd_b: dict, alpha: float = 0.5) -> dict:
    return {
        k: (alpha * sd_a[k] + (1.0 - alpha) * sd_b[k] if sd_a[k].is_floating_point() else sd_a[k])
        for k in sd_a
    }


def load_encoded(path: Path, tok) -> list[dict]:
    items = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            enc = encode_sentence_v4(json.loads(line), tok)
            if enc is not None:
                items.append(enc)
    return items


def main() -> int:
    parser = argparse.ArgumentParser(description="Train or fine-tune UnifiedMweV4 across 12 languages")
    parser.add_argument("--train-jsonl", required=True, type=Path)
    parser.add_argument("--dev-gen-jsonl", required=True, type=Path)
    parser.add_argument("--dev-teacher-jsonl", type=Path)
    parser.add_argument("--vocab-ids", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--model-id", default="jhu-clsp/mmBERT-small")
    parser.add_argument("--init-checkpoint", type=Path)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--lr-bb", type=float, default=5e-5)
    parser.add_argument("--lr-heads", type=float, default=4e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    parser.add_argument("--eval-epoch0", action="store_true")
    parser.add_argument("--qat-epochs", type=int, default=0)
    parser.add_argument("--qat-lr-bb", type=float, default=1e-5)
    parser.add_argument("--qat-lr-heads", type=float, default=5e-5)
    parser.add_argument("--qat-linear-bits", type=int, choices=(4, 8), default=8)
    parser.add_argument("--qat-distill-weight", type=float, default=0.5)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    print(f"UnifiedMweV4 train (SEQ_LEN={SEQ_LEN}) on {device}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model_id, local_files_only=args.local_files_only)
    keep_ids = json.loads(args.vocab_ids.read_text(encoding="utf-8"))
    unk_id = int(tok.unk_token_id or 0)

    init_ckpt = None
    init_sd_cpu = None
    if args.init_checkpoint is not None:
        init_ckpt = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        if list(init_ckpt["keep_ids"]) != list(keep_ids):
            raise ValueError("vocab-ids does not match init-checkpoint keep_ids")
        unk_id = int(init_ckpt["unk_orig_id"])
        init_sd_cpu = {k: v.detach().cpu() for k, v in init_ckpt["state_dict"].items()}

    t0 = time.perf_counter()
    tr_items = load_encoded(args.train_jsonl, tok)
    dv_gen = load_encoded(args.dev_gen_jsonl, tok)
    dv_tea = load_encoded(args.dev_teacher_jsonl, tok) if args.dev_teacher_jsonl else []
    print(f"Encoded train={len(tr_items)}, dev_gen={len(dv_gen)}, dev_teacher={len(dv_tea)}, vocab={len(keep_ids)} in {time.perf_counter() - t0:.1f}s", flush=True)

    tr_loader = DataLoader(SentenceDataset(tr_items), batch_size=args.batch, shuffle=True, collate_fn=collate_fn)
    dv_gen_loader = DataLoader(SentenceDataset(dv_gen), batch_size=64, shuffle=False, collate_fn=collate_fn)
    dv_tea_loader = DataLoader(SentenceDataset(dv_tea), batch_size=64, shuffle=False, collate_fn=collate_fn) if dv_tea else None
    tea_langs = tuple(sorted({x["lang"] for x in dv_tea})) if dv_tea else ()

    model = UnifiedMweV4(
        args.model_id,
        keep_ids=keep_ids,
        num_layers=12,
        exit_layer=4,
        emb_rank=0,
        unk_orig_id=unk_id,
        attn_impl="eager",
        dropout=0.15,
        init_svd=(init_ckpt is None),
        export_mode=False,
    ).to(device)
    if init_sd_cpu is not None:
        model.load_state_dict({k: v.to(device) for k, v in init_sd_cpu.items()})

    bb_params = (
        list(model.backbone.layers.parameters())
        + list(model.emb_table.parameters())
        + list(model.backbone.embeddings.parameters())
        + list(model.exit_norm.parameters())
        + list(model.backbone.final_norm.parameters())
    )
    hd_params = list(model.head_L4.parameters()) + list(model.head_L12.parameters())
    opt = torch.optim.AdamW([
        {"params": bb_params, "lr": args.lr_bb, "weight_decay": 0.01},
        {"params": hd_params, "lr": args.lr_heads, "weight_decay": 0.01},
    ])
    total_steps = args.epochs * len(tr_loader)
    warmup = max(1, int(0.10 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda st: (st + 1) / warmup if st < warmup else 0.5 * (1.0 + math.cos(math.pi * (st - warmup) / max(1, total_steps - warmup))),
    )

    hist: list[dict] = []
    ep_sds: dict[int, dict] = {}
    best_comb = -1.0
    best_sd_cpu = None
    best_tag = ""
    t_start = time.perf_counter()

    def eval_pair() -> tuple[float, float, float, float, float, dict, dict, dict]:
        m_gen, m4_gen, pl_gen, ex_gen = evaluate_12(model, dv_gen_loader, device, ALL_12)
        if dv_tea_loader is not None and tea_langs:
            m_tea, m4_tea, pl_tea, _ = evaluate_12(model, dv_tea_loader, device, tea_langs)
            comb = 0.5 * m_tea + 0.5 * m_gen
        else:
            m_tea, m4_tea, pl_tea = m_gen, m4_gen, {}
            comb = m_gen
        return comb, m_tea, m_gen, m4_tea, m4_gen, pl_tea, pl_gen, ex_gen

    if args.eval_epoch0:
        c0, mt0, mg0, m4t0, m4g0, plt0, plg0, exg0 = eval_pair()
        print(
            f"Ep 0 (init) | comb={c0:.4f} (tea={mt0:.4f}, gen={mg0:.4f}, tea4={m4t0:.4f}) | "
            f"openF1={exg0['open_tok']['best_f1']:.3f}",
            flush=True,
        )
        hist.append({
            "epoch": 0,
            "comb": round(c0, 4),
            "m_tea": round(mt0, 4),
            "m_gen": round(mg0, 4),
            "m4_tea": round(m4t0, 4),
            "m4_gen": round(m4g0, 4),
            "open_tok_gen": exg0["open_tok"],
            "pl_tea": plt0,
            "pl_gen": plg0,
        })

    for ep in range(1, args.epochs + 1):
        model.train()
        t_ep = time.perf_counter()
        lsum = nstep = 0.0
        for batch in tr_loader:
            opt.zero_grad(set_to_none=True)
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
            cl = batch["cand_label"].to(device)
            cw = batch["cand_weight"].to(device)
            cv = batch["cand_valid"].to(device)
            wv = batch["word_valid"].to(device)

            lv12 = verifier_loss(out["cand_12"], cl, cw, cv)
            lo12 = open_loss_safe(out["tok_12"], out["pair_12"], batch, device)
            lv4 = verifier_loss(out["cand_4"], cl, cw, cv)
            lo4 = open_loss_safe(out["tok_4"], out["pair_4"], batch, device)
            d_cand = ((out["cand_4"] - out["cand_12"].detach()) ** 2 * cv).sum() / cv.sum().clamp(min=1.0)
            d_tok = ((out["tok_4"][:, :, 0] - out["tok_12"][:, :, 0].detach()) ** 2 * wv).sum() / wv.sum().clamp(min=1.0)
            loss = lv12 + 0.5 * lo12 + 0.4 * (lv4 + 0.5 * lo4) + 0.25 * d_cand + 0.15 * d_tok
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            lsum += float(loss.item())
            nstep += 1.0

        comb, m_tea, m_gen, m4_tea, m4_gen, pl_tea, pl_gen, ex_gen = eval_pair()
        dt = time.perf_counter() - t_ep
        rec = {
            "epoch": ep,
            "loss": round(lsum / max(1.0, nstep), 4),
            "comb": round(comb, 4),
            "m_tea": round(m_tea, 4),
            "m_gen": round(m_gen, 4),
            "m4_tea": round(m4_tea, 4),
            "m4_gen": round(m4_gen, 4),
            "open_tok_gen": ex_gen["open_tok"],
            "pl_tea": pl_tea,
            "pl_gen": pl_gen,
            "sec": round(dt, 1),
        }
        hist.append(rec)
        print(
            f"Ep {ep}/{args.epochs} | loss={rec['loss']:.4f} | comb={comb:.4f} "
            f"(tea={m_tea:.4f}, gen={m_gen:.4f}, tea4={m4_tea:.4f}) | "
            f"openF1={ex_gen['open_tok']['best_f1']:.3f} | {dt:.1f}s",
            flush=True,
        )
        sd_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        ep_sds[ep] = sd_cpu
        torch.save({"state_dict": sd_cpu, "epoch": ep, "comb": comb, "m_tea": m_tea, "m_gen": m_gen}, args.out_dir / f"ep{ep}.pt")
        if comb > best_comb:
            best_comb = comb
            best_sd_cpu = sd_cpu
            best_tag = f"ep{ep}"
            torch.save({
                "state_dict": sd_cpu,
                "model_id": args.model_id,
                "keep_ids": keep_ids,
                "unk_orig_id": unk_id,
                "emb_rank": 0,
                "num_layers": 12,
                "exit_layer": 4,
                "epoch": ep,
                "comb": comb,
                "m_tea": m_tea,
                "m_gen": m_gen,
                "m4_tea": m4_tea,
                "pl_tea": pl_tea,
                "pl_gen": pl_gen,
                "open_tok_gen": ex_gen["open_tok"],
            }, args.out_dir / "best_fp32.pt")

    ep_hist_by_num = {int(r["epoch"]): r for r in hist if int(r["epoch"]) >= 1}
    candidates = [(best_tag, best_comb, best_sd_cpu, ep_hist_by_num[int(best_tag[2:])])]
    soup_specs: list[tuple[str, dict, dict]] = []
    ep_hist = [r for r in hist if int(r["epoch"]) >= 1]
    if len(ep_hist) >= 2:
        top2 = sorted(ep_hist, key=lambda r: r["comb"], reverse=True)[:2]
        e1, e2 = top2[0]["epoch"], top2[1]["epoch"]
        soup_specs.append((f"soup_{e1}_{e2}", ep_sds[e1], ep_sds[e2]))
    if init_sd_cpu is not None and best_sd_cpu is not None:
        soup_specs.append(("soup_init_best", init_sd_cpu, best_sd_cpu))

    soup_results = {}
    for sname, sda, sdb in soup_specs:
        ssd = blend_sd(sda, sdb, 0.5)
        model.load_state_dict({k: v.to(device) for k, v in ssd.items()})
        sc, sm_tea, sm_gen, sm4_tea, sm4_gen, spl_tea, spl_gen, sex_gen = eval_pair()
        srec = {
            "name": sname,
            "comb": round(sc, 4),
            "m_tea": round(sm_tea, 4),
            "m_gen": round(sm_gen, 4),
            "m4_tea": round(sm4_tea, 4),
            "m4_gen": round(sm4_gen, 4),
            "open_tok_gen": sex_gen["open_tok"],
            "pl_tea": spl_tea,
            "pl_gen": spl_gen,
        }
        soup_results[sname] = srec
        print(f"{sname} | comb={sc:.4f} (tea={sm_tea:.4f}, gen={sm_gen:.4f}, tea4={sm4_tea:.4f}) | openF1={sex_gen['open_tok']['best_f1']:.3f}", flush=True)
        candidates.append((sname, sc, ssd, srec))

    win_name, win_comb, win_sd, win_rec = max(candidates, key=lambda x: x[1])
    torch.save({
        "state_dict": win_sd,
        "model_id": args.model_id,
        "keep_ids": keep_ids,
        "unk_orig_id": unk_id,
        "emb_rank": 0,
        "num_layers": 12,
        "exit_layer": 4,
        "epoch": win_name,
        "comb": win_rec["comb"],
        "m_tea": win_rec["m_tea"],
        "m_gen": win_rec["m_gen"],
        "m4_tea": win_rec["m4_tea"],
        "pl_tea": win_rec["pl_tea"],
        "pl_gen": win_rec["pl_gen"],
        "open_tok_gen": win_rec["open_tok_gen"],
    }, args.out_dir / "winner_fp32.pt")

    qat_summary = None
    if args.qat_epochs > 0:
        print(
            f"\nPhase 2 QAT: {args.qat_epochs} epochs (INT4-block32 emb, INT{args.qat_linear_bits}-chan linear, distill={args.qat_distill_weight})",
            flush=True,
        )
        model.load_state_dict({k: v.to(device) for k, v in win_sd.items()})
        teacher = copy.deepcopy(model).to(device)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

        set_qat_mode(model, True, linear_bits=args.qat_linear_bits)
        qc0, qmt0, qmg0, qm4t0, qm4g0, qplt0, qplg0, qexg0 = eval_pair()
        print(
            f"[QAT] Ep 0 (PTQ-sim) | comb={qc0:.4f} (tea={qmt0:.4f}, gen={qmg0:.4f}, tea4={qm4t0:.4f}) | "
            f"openF1={qexg0['open_tok']['best_f1']:.3f}",
            flush=True,
        )
        qat_hist: list[dict] = [{
            "epoch": 0,
            "comb": round(qc0, 4),
            "m_tea": round(qmt0, 4),
            "m_gen": round(qmg0, 4),
            "m4_tea": round(qm4t0, 4),
            "m4_gen": round(qm4g0, 4),
            "open_tok_gen": qexg0["open_tok"],
            "pl_tea": qplt0,
            "pl_gen": qplg0,
        }]

        q_bb_params = (
            list(model.backbone.layers.parameters())
            + list(model.emb_table.parameters())
            + list(model.backbone.embeddings.parameters())
            + list(model.exit_norm.parameters())
            + list(model.backbone.final_norm.parameters())
        )
        q_hd_params = list(model.head_L4.parameters()) + list(model.head_L12.parameters())
        q_opt = torch.optim.AdamW([
            {"params": q_bb_params, "lr": args.qat_lr_bb, "weight_decay": 0.01},
            {"params": q_hd_params, "lr": args.qat_lr_heads, "weight_decay": 0.01},
        ])
        q_steps = args.qat_epochs * len(tr_loader)
        q_warmup = max(1, int(0.10 * q_steps))
        q_sched = torch.optim.lr_scheduler.LambdaLR(
            q_opt,
            lambda st: (st + 1) / q_warmup if st < q_warmup else 0.5 * (1.0 + math.cos(math.pi * (st - q_warmup) / max(1, q_steps - q_warmup))),
        )
        q_best_comb = qc0
        q_best_sd = win_sd
        q_best_tag = "qat_ep0"
        q_best_rec = qat_hist[0]
        q_ep_sds: dict[int, dict] = {}

        for ep in range(1, args.qat_epochs + 1):
            model.train()
            t_ep = time.perf_counter()
            lsum = nstep = 0.0
            for batch in tr_loader:
                q_opt.zero_grad(set_to_none=True)
                ids = batch["input_ids"].to(device)
                am = batch["attention_mask"].to(device)
                wpm = batch["word_pool_matrix"].to(device)
                wv = batch["word_valid"].to(device)
                cm = batch["cand_mean_mask"].to(device)
                cs = batch["cand_start_mask"].to(device)
                ce = batch["cand_end_mask"].to(device)
                cc = batch["cand_ctx_mask"].to(device)
                cb = batch["cand_tok_bin"].to(device)
                cst = batch["cand_struct"].to(device)

                with torch.no_grad():
                    t_out = teacher(ids, am, wpm, wv, cm, cs, ce, cc, cb, cst)
                out = model(ids, am, wpm, wv, cm, cs, ce, cc, cb, cst)

                cl = batch["cand_label"].to(device)
                cw = batch["cand_weight"].to(device)
                cv = batch["cand_valid"].to(device)

                lv12 = verifier_loss(out["cand_12"], cl, cw, cv)
                lo12 = open_loss_safe(out["tok_12"], out["pair_12"], batch, device)
                lv4 = verifier_loss(out["cand_4"], cl, cw, cv)
                lo4 = open_loss_safe(out["tok_4"], out["pair_4"], batch, device)
                d_self_c = ((out["cand_4"] - out["cand_12"].detach()) ** 2 * cv).sum() / cv.sum().clamp(min=1.0)
                d_self_t = ((out["tok_4"][:, :, 0] - out["tok_12"][:, :, 0].detach()) ** 2 * wv).sum() / wv.sum().clamp(min=1.0)
                task_loss = lv12 + 0.5 * lo12 + 0.4 * (lv4 + 0.5 * lo4) + 0.25 * d_self_c + 0.15 * d_self_t

                dt_c12 = ((out["cand_12"] - t_out["cand_12"]) ** 2 * cv).sum() / cv.sum().clamp(min=1.0)
                dt_c4 = ((out["cand_4"] - t_out["cand_4"]) ** 2 * cv).sum() / cv.sum().clamp(min=1.0)
                dt_t12 = ((out["tok_12"][:, :, 0] - t_out["tok_12"][:, :, 0]) ** 2 * wv).sum() / wv.sum().clamp(min=1.0)
                distill_loss = dt_c12 + 0.5 * dt_c4 + 0.25 * dt_t12

                loss = task_loss + args.qat_distill_weight * distill_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                q_opt.step()
                q_sched.step()
                lsum += float(loss.item())
                nstep += 1.0

            qc, qmt, qmg, qm4t, qm4g, qplt, qplg, qexg = eval_pair()
            dt = time.perf_counter() - t_ep
            qrec = {
                "epoch": ep,
                "loss": round(lsum / max(1.0, nstep), 4),
                "comb": round(qc, 4),
                "m_tea": round(qmt, 4),
                "m_gen": round(qmg, 4),
                "m4_tea": round(qm4t, 4),
                "m4_gen": round(qm4g, 4),
                "open_tok_gen": qexg["open_tok"],
                "pl_tea": qplt,
                "pl_gen": qplg,
                "sec": round(dt, 1),
            }
            qat_hist.append(qrec)
            print(
                f"[QAT] Ep {ep}/{args.qat_epochs} | loss={qrec['loss']:.4f} | comb={qc:.4f} "
                f"(tea={qmt:.4f}, gen={qmg:.4f}, tea4={qm4t:.4f}) | openF1={qexg['open_tok']['best_f1']:.3f} | {dt:.1f}s",
                flush=True,
            )
            q_sd_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            q_ep_sds[ep] = q_sd_cpu
            torch.save({"state_dict": q_sd_cpu, "epoch": ep, "comb": qc, "m_tea": qmt, "m_gen": qmg}, args.out_dir / f"qat_ep{ep}.pt")
            if qc > q_best_comb:
                q_best_comb = qc
                q_best_sd = q_sd_cpu
                q_best_tag = f"qat_ep{ep}"
                q_best_rec = qrec

        q_cands = [(q_best_tag, q_best_comb, q_best_sd, q_best_rec)]
        q_soup_specs: list[tuple[str, dict, dict]] = [("qat_soup_fp32_best", win_sd, q_best_sd)]
        if 1 in q_ep_sds and 2 in q_ep_sds:
            q_soup_specs.append(("qat_soup_ep1_ep2", q_ep_sds[1], q_ep_sds[2]))
        q_soups = {}
        for sname, sda, sdb in q_soup_specs:
            ssd = blend_sd(sda, sdb, 0.5)
            model.load_state_dict({k: v.to(device) for k, v in ssd.items()})
            sc, smt, smg, sm4t, sm4g, splt, splg, sexg = eval_pair()
            srec = {
                "name": sname,
                "comb": round(sc, 4),
                "m_tea": round(smt, 4),
                "m_gen": round(smg, 4),
                "m4_tea": round(sm4t, 4),
                "m4_gen": round(sm4g, 4),
                "open_tok_gen": sexg["open_tok"],
                "pl_tea": splt,
                "pl_gen": splg,
            }
            q_soups[sname] = srec
            print(
                f"[QAT] {sname} | comb={sc:.4f} (tea={smt:.4f}, gen={smg:.4f}, tea4={sm4t:.4f}) | "
                f"openF1={sexg['open_tok']['best_f1']:.3f}",
                flush=True,
            )
            q_cands.append((sname, sc, ssd, srec))

        qw_name, qw_comb, qw_sd, qw_rec = max(q_cands, key=lambda x: x[1])
        torch.save({
            "state_dict": qw_sd,
            "model_id": args.model_id,
            "keep_ids": keep_ids,
            "unk_orig_id": unk_id,
            "emb_rank": 0,
            "num_layers": 12,
            "exit_layer": 4,
            "epoch": qw_name,
            "linear_bits": args.qat_linear_bits,
            "comb": qw_rec["comb"],
            "m_tea": qw_rec["m_tea"],
            "m_gen": qw_rec["m_gen"],
            "m4_tea": qw_rec["m4_tea"],
            "pl_tea": qw_rec["pl_tea"],
            "pl_gen": qw_rec["pl_gen"],
            "open_tok_gen": qw_rec["open_tok_gen"],
        }, args.out_dir / "winner_qat.pt")
        qat_summary = {
            "linear_bits": args.qat_linear_bits,
            "distill_weight": args.qat_distill_weight,
            "winner": qw_name,
            "winner_comb": round(qw_comb, 4),
            "ptq_sim_comb": round(qc0, 4),
            "soups": q_soups,
            "history": qat_hist,
        }
        del teacher

    total_min = (time.perf_counter() - t_start) / 60.0
    summary = {
        "total_min": round(total_min, 2),
        "winner": win_name,
        "winner_comb": round(win_comb, 4),
        "soups": soup_results,
        "history": hist,
    }
    if qat_summary is not None:
        summary["qat"] = qat_summary
    (args.out_dir / "train_history.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"DONE in {total_min:.2f} min | FP32 Winner: {win_name} (comb={win_comb:.4f})", flush=True)
    if qat_summary is not None:
        print(f"QAT Winner: {qat_summary['winner']} (comb={qat_summary['winner_comb']:.4f} vs PTQ-sim={qat_summary['ptq_sim_comb']:.4f})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
