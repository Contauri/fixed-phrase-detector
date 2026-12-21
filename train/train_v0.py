"""Train and evaluate pruned mmBERT-small Student v0 across all 12 languages."""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from model import PrunedMmBertMwe, compute_loss, decode_fixed_phrases

MWE_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = MWE_ROOT / "data"
TRAIN_PATH = DATA_DIR / "train" / "v0-train.jsonl"
EVAL_DIR = DATA_DIR / "eval"
EVAL_PRELABEL_DIR = DATA_DIR / "eval-prelabelled"
CKPT_DIR = MWE_ROOT / "checkpoints" / "v0"
REPORT_PATH = MWE_ROOT / "reports" / "step2b-student-v0-report.md"

APP_LANGUAGES = ["en", "es", "ca", "fr", "de", "it", "pt", "nl", "pl", "sv", "ru", "uk"]
PARSEME_LANGS = {"en", "fr", "pt", "nl", "sv"}

MAX_SEQ_LEN = 128
BATCH_SIZE = 16
GRAD_ACCUM = 2
EPOCHS = 4
LR_BACKBONE = 3e-5
LR_HEADS = 3e-4
WEIGHT_DECAY = 0.01
SEED = 967


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass
class EncodedExample:
    lang: str
    input_ids: list[int]
    word_spans: list[tuple[int, int]]  # inclusive-exclusive subword ranges per kept word
    token_ids: list[int]  # 1-based surface token IDs for kept words
    fixed_phrases: list[dict]  # {"tokens": [int], "weight": float}
    names: list[dict]
    masked_phrases: list[dict]
    has_name_labels: bool
    gold_spans: list[tuple[int, ...]]  # for eval
    gold_disc: list[bool]


def encode_words(
    tokenizer,
    words: list[str],
    token_ids: list[int],
    max_seq_len: int = MAX_SEQ_LEN,
) -> tuple[list[int], list[tuple[int, int]], list[int]]:
    enc = tokenizer(
        words,
        is_split_into_words=True,
        truncation=True,
        max_length=max_seq_len,
        return_attention_mask=False,
        return_token_type_ids=False,
    )
    input_ids = enc["input_ids"]
    w_ids = enc.word_ids()
    spans_map: dict[int, list[int]] = {}
    for pos, wid in enumerate(w_ids):
        if wid is None:
            continue
        if wid not in spans_map:
            spans_map[wid] = [pos, pos + 1]
        else:
            spans_map[wid][1] = pos + 1

    kept_spans: list[tuple[int, int]] = []
    kept_tids: list[int] = []
    for wid in sorted(spans_map.keys()):
        if wid < len(token_ids):
            kept_spans.append((spans_map[wid][0], spans_map[wid][1]))
            kept_tids.append(token_ids[wid])
    return input_ids, kept_spans, kept_tids


class MweDataset(Dataset):
    def __init__(self, items: list[EncodedExample]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> EncodedExample:
        return self.items[idx]


def collate_batch(batch: list[EncodedExample], pad_id: int) -> dict:
    bsz = len(batch)
    max_l = max(len(x.input_ids) for x in batch)
    max_w = max(max(1, len(x.word_spans)) for x in batch)

    input_ids = torch.full((bsz, max_l), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_l), dtype=torch.long)
    word_pool = torch.zeros((bsz, max_w, max_l), dtype=torch.float32)

    fixed_tok_target = torch.zeros((bsz, max_w), dtype=torch.float32)
    fixed_tok_weight = torch.zeros((bsz, max_w), dtype=torch.float32)
    name_tok_target = torch.zeros((bsz, max_w), dtype=torch.float32)
    name_tok_weight = torch.zeros((bsz, max_w), dtype=torch.float32)
    pair_target = torch.zeros((bsz, max_w, max_w), dtype=torch.float32)
    pair_weight = torch.zeros((bsz, max_w, max_w), dtype=torch.float32)

    for b, ex in enumerate(batch):
        l_len = len(ex.input_ids)
        w_len = len(ex.word_spans)
        input_ids[b, :l_len] = torch.tensor(ex.input_ids, dtype=torch.long)
        attention_mask[b, :l_len] = 1
        tid_to_pos = {tid: pos for pos, tid in enumerate(ex.token_ids)}

        for pos, (s, e) in enumerate(ex.word_spans):
            span_len = max(1, e - s)
            word_pool[b, pos, s:e] = 1.0 / span_len

        if w_len > 0:
            fixed_tok_weight[b, :w_len] = 1.0
            pair_weight[b, :w_len, :w_len] = 1.0
            if ex.has_name_labels:
                name_tok_weight[b, :w_len] = 1.0

        # Apply 1-of-3 masked spans first (weight 0 so ambiguous spans do not penalize the model).
        for mp in ex.masked_phrases:
            idxs = [tid_to_pos[t] for t in mp["tokens"] if t in tid_to_pos]
            for i in idxs:
                fixed_tok_weight[b, i] = 0.0
            for a in range(len(idxs)):
                for c in range(a + 1, len(idxs)):
                    i, j = idxs[a], idxs[c]
                    pair_weight[b, i, j] = 0.0
                    pair_weight[b, j, i] = 0.0

        # Apply positive fixed-phrase targets (3/3 weight 1.0, 2/3 weight 0.65).
        for fp in ex.fixed_phrases:
            w = float(fp["weight"])
            idxs = [tid_to_pos[t] for t in fp["tokens"] if t in tid_to_pos]
            if len(idxs) < 2:
                continue
            for i in idxs:
                fixed_tok_target[b, i] = 1.0
                fixed_tok_weight[b, i] = max(fixed_tok_weight[b, i].item(), w)
            for a in range(len(idxs)):
                for c in range(a + 1, len(idxs)):
                    i, j = idxs[a], idxs[c]
                    pair_target[b, i, j] = 1.0
                    pair_target[b, j, i] = 1.0
                    pair_weight[b, i, j] = w
                    pair_weight[b, j, i] = w

        if ex.has_name_labels:
            for nm in ex.names:
                w = float(nm["weight"])
                for t in nm["tokens"]:
                    if t in tid_to_pos:
                        pos = tid_to_pos[t]
                        name_tok_target[b, pos] = 1.0
                        name_tok_weight[b, pos] = w

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "word_pool": word_pool,
        "fixed_tok_target": fixed_tok_target,
        "fixed_tok_weight": fixed_tok_weight,
        "name_tok_target": name_tok_target,
        "name_tok_weight": name_tok_weight,
        "pair_target": pair_target,
        "pair_weight": pair_weight,
        "examples": batch,
    }


def load_train_examples(tokenizer) -> list[EncodedExample]:
    items: list[EncodedExample] = []
    with TRAIN_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            input_ids, spans, kept_tids = encode_words(tokenizer, r["tokens"], r["token_ids"])
            if not spans:
                continue
            items.append(
                EncodedExample(
                    lang=r["lang"],
                    input_ids=input_ids,
                    word_spans=spans,
                    token_ids=kept_tids,
                    fixed_phrases=r["fixed_phrases"],
                    names=r["names"],
                    masked_phrases=r["masked_phrases"],
                    has_name_labels=bool(r["has_name_labels"]),
                    gold_spans=[],
                    gold_disc=[],
                )
            )
    return items


def load_eval_splits(tokenizer) -> dict[str, dict[str, list[EncodedExample]]]:
    out: dict[str, dict[str, list[EncodedExample]]] = {}
    for lang in APP_LANGUAGES:
        is_parseme = lang in PARSEME_LANGS
        path = (EVAL_DIR / f"{lang}.json") if is_parseme else (EVAL_PRELABEL_DIR / f"{lang}.json")
        data = json.loads(path.read_text(encoding="utf-8"))
        out[lang] = {}
        for split in ("val", "test"):
            exs: list[EncodedExample] = []
            for s in data.get(split, []):
                words = [t["form"] for t in s["tokens"]]
                tids = [int(t["id"]) for t in s["tokens"]]
                input_ids, spans, kept_tids = encode_words(tokenizer, words, tids)
                if not spans:
                    continue
                kept_set = set(kept_tids)
                gold_spans: list[tuple[int, ...]] = []
                gold_disc: list[bool] = []
                if is_parseme:
                    for m in s.get("mwes", []):
                        mt = tuple(sorted(int(x) for x in m["tokenIds"] if int(x) in kept_set))
                        if len(mt) >= 2:
                            gold_spans.append(mt)
                            gold_disc.append(bool(m.get("isDiscontinuous", mt[-1] - mt[0] + 1 > len(mt))))
                else:
                    for p in s.get("phrases", []):
                        if p.get("type") == "name":
                            continue
                        pt = tuple(sorted(int(x) for x in p["tokens"] if int(x) in kept_set))
                        if len(pt) >= 2:
                            gold_spans.append(pt)
                            gold_disc.append(bool(p.get("isDiscontinuous", pt[-1] - pt[0] + 1 > len(pt))))
                exs.append(
                    EncodedExample(
                        lang=lang,
                        input_ids=input_ids,
                        word_spans=spans,
                        token_ids=kept_tids,
                        fixed_phrases=[],
                        names=[],
                        masked_phrases=[],
                        has_name_labels=False,
                        gold_spans=gold_spans,
                        gold_disc=gold_disc,
                    )
                )
            out[lang][split] = exs
    return out


@torch.no_grad()
def predict_probabilities(
    model: PrunedMmBertMwe,
    examples: list[EncodedExample],
    pad_id: int,
    device: torch.device,
    batch_size: int = 32,
) -> list[tuple[list[float], list[list[float]]]]:
    model.eval()
    loader = DataLoader(
        MweDataset(examples),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_batch(b, pad_id),
    )
    preds: list[tuple[list[float], list[list[float]]]] = []
    for batch in loader:
        tok_logits, pair_logits = model(
            batch["input_ids"].to(device),
            batch["attention_mask"].to(device),
            batch["word_pool"].to(device),
        )
        tok_p = torch.sigmoid(tok_logits[:, :, 0]).cpu().tolist()
        pair_p = torch.sigmoid(pair_logits).cpu().tolist()
        for idx, ex in enumerate(batch["examples"]):
            w_len = len(ex.word_spans)
            preds.append((tok_p[idx][:w_len], [row[:w_len] for row in pair_p[idx][:w_len]]))
    return preds


def score_predictions(
    examples: list[EncodedExample],
    probs: list[tuple[list[float], list[list[float]]]],
    tok_thresh: float,
    pair_thresh: float,
) -> dict:
    gold_total = 0
    gold_cont = 0
    gold_disc = 0
    pred_total = 0
    exact_tp = 0
    rel_tp = 0
    cont_tp = 0
    disc_tp = 0

    for ex, (tp, pp) in zip(examples, probs):
        golds = ex.gold_spans
        gold_total += len(golds)
        for d in ex.gold_disc:
            if d:
                gold_disc += 1
            else:
                gold_cont += 1
        preds = decode_fixed_phrases(tp, pp, ex.token_ids, tok_thresh, pair_thresh)
        pred_total += len(preds)
        matched: set[int] = set()
        for p in preds:
            found = -1
            for gi, g in enumerate(golds):
                if gi not in matched and p == g:
                    found = gi
                    break
            if found >= 0:
                matched.add(found)
                exact_tp += 1
                rel_tp += 1
                if ex.gold_disc[found]:
                    disc_tp += 1
                else:
                    cont_tp += 1
            elif any(len(set(p).intersection(g)) >= 2 for g in golds):
                rel_tp += 1

    ex_p = exact_tp / pred_total if pred_total else 0.0
    ex_r = exact_tp / gold_total if gold_total else 0.0
    ex_f1 = (2 * ex_p * ex_r / (ex_p + ex_r)) if (ex_p + ex_r) else 0.0
    rel_p = rel_tp / pred_total if pred_total else 0.0
    rel_r = rel_tp / gold_total if gold_total else 0.0
    return {
        "pred": pred_total,
        "gold": gold_total,
        "exact_tp": exact_tp,
        "exact_p": ex_p,
        "exact_r": ex_r,
        "exact_f1": ex_f1,
        "rel_p": rel_p,
        "rel_r": rel_r,
        "cont_r": (cont_tp / gold_cont) if gold_cont else 0.0,
        "disc_r": (disc_tp / gold_disc) if gold_disc else 0.0,
        "tok_thresh": tok_thresh,
        "pair_thresh": pair_thresh,
    }


def calibrate_thresholds(
    val_examples: list[EncodedExample],
    val_probs: list[tuple[list[float], list[list[float]]]],
) -> tuple[tuple[float, float], tuple[float, float]]:
    tok_grid = [0.35, 0.45, 0.55, 0.65, 0.72, 0.78, 0.84, 0.90, 0.94]
    pair_grid = [0.35, 0.45, 0.55, 0.65, 0.72, 0.78, 0.84, 0.90, 0.94]

    best_f1 = (-1.0, (0.55, 0.55))
    best_hp = (-1.0, -1.0, (0.84, 0.84))  # (rel_p >= 0.95 flag / rel_p, exact_r, pair)
    best_hp_95 = (-1.0, (0.84, 0.84))  # (exact_r when rel_p >= 0.95 and pred >= 3)

    for tt in tok_grid:
        for pt in pair_grid:
            s = score_predictions(val_examples, val_probs, tt, pt)
            if s["exact_f1"] > best_f1[0]:
                best_f1 = (s["exact_f1"], (tt, pt))
            if s["pred"] >= 3:
                if s["rel_p"] >= 0.95 and s["exact_r"] > best_hp_95[0]:
                    best_hp_95 = (s["exact_r"], (tt, pt))
                if (s["rel_p"], s["exact_r"]) > (best_hp[0], best_hp[1]):
                    best_hp = (s["rel_p"], s["exact_r"], (tt, pt))

    hp_pair = best_hp_95[1] if best_hp_95[0] >= 0 else best_hp[2]
    return best_f1[1], hp_pair


def benchmark_cpu_latency(
    model: PrunedMmBertMwe,
    examples: list[EncodedExample],
    pad_id: int,
) -> tuple[float, float]:
    cpu_model = model.to(torch.device("cpu")).eval()
    sample = examples[:100]
    times_ms: list[float] = []
    with torch.no_grad():
        # Warmup
        for ex in sample[:5]:
            b = collate_batch([ex], pad_id)
            cpu_model(b["input_ids"], b["attention_mask"], b["word_pool"])
        for ex in sample:
            b = collate_batch([ex], pad_id)
            t0 = time.perf_counter()
            tok_l, pair_l = cpu_model(b["input_ids"], b["attention_mask"], b["word_pool"])
            tp = torch.sigmoid(tok_l[0, : len(ex.word_spans), 0]).tolist()
            pp = torch.sigmoid(pair_l[0, : len(ex.word_spans), : len(ex.word_spans)]).tolist()
            decode_fixed_phrases(tp, pp, ex.token_ids, 0.55, 0.55)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    times_ms.sort()
    p50 = times_ms[int(len(times_ms) * 0.50)]
    p95 = times_ms[min(len(times_ms) - 1, int(len(times_ms) * 0.95))]
    return p50, p95


def fmt_pct(v: float) -> str:
    return f"{v * 100:.1f}%"


def main() -> None:
    set_seed(SEED)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    vocab_meta = json.loads((CKPT_DIR / "vocab_keep_ids.json").read_text(encoding="utf-8"))
    model_id = vocab_meta["model_id"]
    keep_ids = vocab_meta["keep_ids"]
    unk_orig_id = vocab_meta["unk_token_id"]

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    print("Encoding train and eval sets...")
    train_items = load_train_examples(tokenizer)
    eval_splits = load_eval_splits(tokenizer)
    print(f"Train examples: {len(train_items)}")

    print("Building pruned mmBERT-small...")
    model = PrunedMmBertMwe(
        model_id=model_id,
        keep_ids=keep_ids,
        unk_orig_id=unk_orig_id,
        attn_impl="sdpa",
    ).to(device)

    pruned_params = sum(p.numel() for p in model.parameters())
    emb_saved = (model.orig_vocab_size - model.pruned_vocab_size) * model.hidden_size
    orig_params = pruned_params + emb_saved
    print(
        f"Params: {pruned_params:,} pruned (orig ~{orig_params:,}, "
        f"saved {emb_saved:,} embedding params, est INT8 ~{pruned_params / 1_000_000:.1f} MB)"
    )

    backbone_params = list(model.backbone.parameters())
    head_params = [
        p for n, p in model.named_parameters() if not n.startswith("backbone.")
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": LR_BACKBONE, "weight_decay": WEIGHT_DECAY},
            {"params": head_params, "lr": LR_HEADS, "weight_decay": WEIGHT_DECAY},
        ]
    )
    steps_per_epoch = math.ceil(len(train_items) / (BATCH_SIZE * GRAD_ACCUM))
    total_steps = steps_per_epoch * EPOCHS
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, int(total_steps * 0.1), total_steps
    )

    train_loader = DataLoader(
        MweDataset(train_items),
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=lambda b: collate_batch(b, pad_id),
    )

    best_score = -1.0
    best_epoch = -1
    epoch_logs: list[dict] = []
    best_ckpt_path = CKPT_DIR / "best.pt"
    t_start = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        ep_t0 = time.perf_counter()
        running = {"tok": 0.0, "pair": 0.0, "name": 0.0, "total": 0.0}
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(train_loader, start=1):
            tok_l, pair_l = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
                batch["word_pool"].to(device),
            )
            loss, parts = compute_loss(
                tok_l,
                pair_l,
                batch["fixed_tok_target"].to(device),
                batch["fixed_tok_weight"].to(device),
                batch["name_tok_target"].to(device),
                batch["name_tok_weight"].to(device),
                batch["pair_target"].to(device),
                batch["pair_weight"].to(device),
            )
            (loss / GRAD_ACCUM).backward()
            for k in running:
                running[k] += parts[k]

            if step % GRAD_ACCUM == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        ep_sec = time.perf_counter() - ep_t0
        n_batches = max(1, len(train_loader))
        avg_loss = {k: v / n_batches for k, v in running.items()}

        # Validate across all 12 languages at default (0.55, 0.55)
        parseme_f1s = []
        teacher_f1s = []
        for lang in APP_LANGUAGES:
            probs = predict_probabilities(model, eval_splits[lang]["val"], pad_id, device)
            sc = score_predictions(eval_splits[lang]["val"], probs, 0.55, 0.55)
            if lang in PARSEME_LANGS:
                parseme_f1s.append(sc["exact_f1"])
            else:
                teacher_f1s.append(sc["exact_f1"])
        macro_p = float(np.mean(parseme_f1s))
        macro_t = float(np.mean(teacher_f1s))
        macro_all = float(np.mean(parseme_f1s + teacher_f1s))
        epoch_logs.append(
            {
                "epoch": epoch,
                "sec": ep_sec,
                "loss": avg_loss["total"],
                "tok_loss": avg_loss["tok"],
                "pair_loss": avg_loss["pair"],
                "name_loss": avg_loss["name"],
                "val_parseme_f1": macro_p,
                "val_teacher_f1": macro_t,
                "val_all_f1": macro_all,
            }
        )
        print(
            f"Epoch {epoch}/{EPOCHS} ({ep_sec:.1f}s) | loss={avg_loss['total']:.4f} "
            f"(tok={avg_loss['tok']:.3f} pair={avg_loss['pair']:.3f} name={avg_loss['name']:.3f}) | "
            f"val F1 parseme={macro_p * 100:.1f} teacher={macro_t * 100:.1f} all={macro_all * 100:.1f}",
            flush=True,
        )
        if macro_all > best_score:
            best_score = macro_all
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "model_id": model_id,
                    "keep_ids": keep_ids,
                    "unk_orig_id": unk_orig_id,
                },
                best_ckpt_path,
            )

    total_train_min = (time.perf_counter() - t_start) / 60.0
    print(f"Loaded best checkpoint from epoch {best_epoch} (val all F1={best_score * 100:.1f})")
    ckpt = torch.load(best_ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])

    # Per-language threshold calibration on val -> final untouched test evaluation.
    test_f1_results: dict[str, dict] = {}
    test_hp_results: dict[str, dict] = {}
    calibrations: dict[str, dict] = {}

    for lang in APP_LANGUAGES:
        val_probs = predict_probabilities(model, eval_splits[lang]["val"], pad_id, device)
        test_probs = predict_probabilities(model, eval_splits[lang]["test"], pad_id, device)
        best_f1_th, best_hp_th = calibrate_thresholds(eval_splits[lang]["val"], val_probs)
        test_f1_results[lang] = score_predictions(
            eval_splits[lang]["test"], test_probs, best_f1_th[0], best_f1_th[1]
        )
        test_hp_results[lang] = score_predictions(
            eval_splits[lang]["test"], test_probs, best_hp_th[0], best_hp_th[1]
        )
        calibrations[lang] = {"f1": best_f1_th, "hp": best_hp_th}

    fp32_mb = best_ckpt_path.stat().st_size / (1024 * 1024)
    est_int8_mb = pruned_params / (1024 * 1024)

    # Save calibration alongside checkpoint.
    (CKPT_DIR / "thresholds.json").write_text(json.dumps(calibrations, indent=2), encoding="utf-8")

    # CPU single-sentence latency benchmark.
    cpu_sample = eval_splits["nl"]["test"] + eval_splits["uk"]["test"]
    p50_ms, p95_ms = benchmark_cpu_latency(model, cpu_sample, pad_id)

    # Save JSON summary.
    summary = {
        "best_epoch": best_epoch,
        "train_minutes": total_train_min,
        "orig_params": orig_params,
        "pruned_params": pruned_params,
        "orig_vocab": model.orig_vocab_size,
        "pruned_vocab": model.pruned_vocab_size,
        "fp32_ckpt_mb": fp32_mb,
        "est_int8_mb": est_int8_mb,
        "cpu_p50_ms": p50_ms,
        "cpu_p95_ms": p95_ms,
        "epoch_logs": epoch_logs,
        "test_f1": test_f1_results,
        "test_hp": test_hp_results,
    }
    (CKPT_DIR / "results-v0.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Write Markdown report following repo prose rules.
    weakest_parseme = min(PARSEME_LANGS, key=lambda l: test_f1_results[l]["exact_f1"])
    weakest_teacher = min(
        [l for l in APP_LANGUAGES if l not in PARSEME_LANGS],
        key=lambda l: test_f1_results[l]["exact_f1"],
    )

    lines: list[str] = []
    lines.append("# Step 2B Student v0 report (`mmBERT-small` pruned to 12 languages)")
    lines.append("")
    lines.append(f"- Date: {time.strftime('%Y-%m-%d')}")
    lines.append(f"- Device: `{device}` (training wall time {total_train_min:.1f} min for {EPOCHS} epochs, best epoch {best_epoch})")
    lines.append(f"- Training set: `{len(train_items)}` examples (`pilot-12k-labelled.jsonl` with clitic recovery plus clean PARSEME train)")
    lines.append(f"- Paid API spend for Student v0: $0.00")
    lines.append(f"- Vocabulary pruning: {model.pruned_vocab_size:,} of {model.orig_vocab_size:,} tokens ({model.pruned_vocab_size / model.orig_vocab_size * 100:.1f}%)")
    lines.append(f"- Parameters: {pruned_params:,} pruned (original ~{orig_params:,})")
    lines.append(f"- Footprint: {fp32_mb:.1f} MB FP32 checkpoint, estimated ~{est_int8_mb:.1f} MB INT8 weights")
    lines.append(f"- Single-sentence CPU inference latency (100 sentences): p50 {p50_ms:.1f} ms, p95 {p95_ms:.1f} ms")
    lines.append(f"- Weakest PARSEME gold language (F1 operating point): `{weakest_parseme}` ({test_f1_results[weakest_parseme]['exact_f1'] * 100:.1f} F1)")
    lines.append(f"- Weakest teacher-consensus language (F1 operating point): `{weakest_teacher}` ({test_f1_results[weakest_teacher]['exact_f1'] * 100:.1f} F1)")
    lines.append("")
    lines.append("## Epoch curve (`val`, default thresholds 0.55 and 0.55)")
    lines.append("")
    lines.append("| Epoch | Time (s) | Loss | Tok | Pair | Name | Val PARSEME F1 | Val teacher F1 | Val all F1 |")
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for log in epoch_logs:
        lines.append(
            f"| {log['epoch']} | {log['sec']:.1f} | {log['loss']:.4f} | {log['tok_loss']:.3f} | "
            f"{log['pair_loss']:.3f} | {log['name_loss']:.3f} | {log['val_parseme_f1'] * 100:.1f} | "
            f"{log['val_teacher_f1'] * 100:.1f} | {log['val_all_f1'] * 100:.1f} |"
        )
    lines.append("")
    lines.append("## Frozen test results (best F1 operating point calibrated on `val`)")
    lines.append("")
    lines.append("PARSEME languages measure gold accuracy. The other seven languages measure agreement against the 3-teacher ensemble.")
    lines.append("")
    lines.append("| Lang | Eval kind | Thresholds (tok, pair) | Pred of gold | Exact P | Exact R | Exact F1 | Relaxed P | Cont R | Disc R |")
    lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for lang in APP_LANGUAGES:
        s = test_f1_results[lang]
        kind = "PARSEME gold" if lang in PARSEME_LANGS else "Teacher consensus"
        lines.append(
            f"| `{lang}` | {kind} | ({s['tok_thresh']:.2f}, {s['pair_thresh']:.2f}) | {s['pred']} of {s['gold']} | "
            f"{fmt_pct(s['exact_p'])} | {fmt_pct(s['exact_r'])} | {s['exact_f1'] * 100:.1f} | "
            f"{fmt_pct(s['rel_p'])} | {fmt_pct(s['cont_r'])} | {fmt_pct(s['disc_r'])} |"
        )
    lines.append("")
    lines.append("## Frozen test results (high-precision operating point calibrated on `val`)")
    lines.append("")
    lines.append("| Lang | Eval kind | Thresholds (tok, pair) | Pred of gold | Exact P | Exact R | Exact F1 | Relaxed P | Cont R | Disc R |")
    lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for lang in APP_LANGUAGES:
        s = test_hp_results[lang]
        kind = "PARSEME gold" if lang in PARSEME_LANGS else "Teacher consensus"
        lines.append(
            f"| `{lang}` | {kind} | ({s['tok_thresh']:.2f}, {s['pair_thresh']:.2f}) | {s['pred']} of {s['gold']} | "
            f"{fmt_pct(s['exact_p'])} | {fmt_pct(s['exact_r'])} | {s['exact_f1'] * 100:.1f} | "
            f"{fmt_pct(s['rel_p'])} | {fmt_pct(s['cont_r'])} | {fmt_pct(s['disc_r'])} |"
        )
    lines.append("")
    lines.append("## LiteRT export note")
    lines.append("")
    lines.append("Check the venv output for whether `litert-torch` installed on Python 3.14. INT8 size above is estimated as 1 byte per pruned parameter until `.tflite` export runs.")
    lines.append("")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
