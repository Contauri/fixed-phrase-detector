"""Two-stage Student v4 training (Stage A: v3 + 2x Sonnet book; Stage B: Sonnet polish) + 50/50 soup."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from model import PrunedMmBertMwe, compute_loss
import train_v3 as tv3

REPO_ROOT = Path(__file__).resolve().parent.parent

STAGE_A_EPOCHS = 3
STAGE_A_LR_BACKBONE = 2.5e-5
STAGE_A_LR_HEADS = 2.5e-4
STAGE_A_LABEL_SMOOTHING = 0.02

STAGE_B_EPOCHS = 1
STAGE_B_LR_BACKBONE = 8e-6
STAGE_B_LR_HEADS = 8e-5
STAGE_B_LABEL_SMOOTHING = 0.01

BATCH_SIZE = 16
GRAD_ACCUM = 2
WEIGHT_DECAY = 0.02
DROPOUT = 0.15
INTER_PHRASE_NEG_WEIGHT = 6.0
SEED = 967


def load_jsonl_examples(path: Path, tokenizer) -> list[tv3.EncodedExample]:
    items: list[tv3.EncodedExample] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            input_ids, spans, kept_tids = tv3.encode_words(tokenizer, r["tokens"], r["token_ids"])
            if not spans:
                continue
            items.append(
                tv3.EncodedExample(
                    lang=r["lang"],
                    input_ids=input_ids,
                    word_spans=spans,
                    token_ids=kept_tids,
                    fixed_phrases=r["fixed_phrases"],
                    names=r["names"],
                    masked_phrases=r["masked_phrases"],
                    has_name_labels=bool(r["has_name_labels"]),
                    neg_weight=float(r.get("neg_weight", 1.0)),
                    gold_spans=[],
                    gold_disc=[],
                )
            )
    return items


def run_eval_epoch(model, eval_splits, pad_id, device) -> tuple[float, float, float]:
    parseme_f1s = []
    teacher_f1s = []
    for lang in tv3.APP_LANGUAGES:
        vl = tv3.predict_logits(model, eval_splits[lang]["val"], pad_id, device)
        vp = tv3.apply_temperature(vl, 1.0, 1.0)
        sc = tv3.score_predictions(eval_splits[lang]["val"], vp, 0.55, 0.55)
        if lang in tv3.PARSEME_LANGS:
            parseme_f1s.append(sc["exact_f1"])
        else:
            teacher_f1s.append(sc["exact_f1"])
    return float(np.mean(parseme_f1s)), float(np.mean(teacher_f1s)), float(np.mean(parseme_f1s + teacher_f1s))


def train_stage(
    stage_name: str,
    model: PrunedMmBertMwe,
    train_items: list[tv3.EncodedExample],
    eval_splits,
    pad_id: int,
    device: torch.device,
    epochs: int,
    lr_backbone: float,
    lr_heads: float,
    warmup_ratio: float,
    label_smoothing: float,
    out_ckpt: Path,
    meta: dict,
) -> list[dict]:
    backbone_params = list(model.backbone.parameters())
    head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": lr_backbone, "weight_decay": WEIGHT_DECAY},
            {"params": head_params, "lr": lr_heads, "weight_decay": WEIGHT_DECAY},
        ]
    )
    steps_per_epoch = math.ceil(len(train_items) / (BATCH_SIZE * GRAD_ACCUM))
    total_steps = steps_per_epoch * epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * warmup_ratio), total_steps)

    loader = DataLoader(
        tv3.MweDataset(train_items),
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=lambda b: tv3.collate_batch(b, pad_id),
    )

    best_score = -1.0
    logs: list[dict] = []
    for epoch in range(1, epochs + 1):
        model.train()
        ep_t0 = time.perf_counter()
        running = {"tok": 0.0, "pair": 0.0, "name": 0.0, "total": 0.0}
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(loader, start=1):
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
                label_smoothing=label_smoothing,
                example_neg_weight=batch["neg_weight"].to(device),
                inter_phrase_neg_weight=INTER_PHRASE_NEG_WEIGHT,
            )
            (loss / GRAD_ACCUM).backward()
            for k in running:
                running[k] += parts[k]
            if step % GRAD_ACCUM == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        ep_sec = time.perf_counter() - ep_t0
        n_batches = max(1, len(loader))
        avg_loss = {k: v / n_batches for k, v in running.items()}
        macro_p, macro_t, macro_all = run_eval_epoch(model, eval_splits, pad_id, device)
        log = {
            "stage": stage_name,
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
        logs.append(log)
        print(
            f"[{stage_name}] Epoch {epoch}/{epochs} ({ep_sec:.1f}s) | loss={avg_loss['total']:.4f} "
            f"(tok={avg_loss['tok']:.3f} pair={avg_loss['pair']:.3f} name={avg_loss['name']:.3f}) | "
            f"val F1 parseme={macro_p * 100:.1f} teacher={macro_t * 100:.1f} all={macro_all * 100:.1f}",
            flush=True,
        )
        if macro_all > best_score or epochs == 1:
            best_score = macro_all
            torch.save(
                {
                    "stage": stage_name,
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    **meta,
                },
                out_ckpt,
            )
    return logs


def evaluate_variant(model, eval_splits, pad_id: int, device: torch.device) -> dict:
    val_logits_map = {n: tv3.predict_logits(model, d["val"], pad_id, device) for n, d in eval_splits.items()}
    test_logits_map = {n: tv3.predict_logits(model, d["test"], pad_id, device) for n, d in eval_splits.items()}
    t_tok, t_pair = tv3.fit_temperature(eval_splits, val_logits_map)
    test_f1 = {}
    test_hp = {}
    cals = {}
    for n in eval_splits:
        vp = tv3.apply_temperature(val_logits_map[n], t_tok, t_pair)
        tp = tv3.apply_temperature(test_logits_map[n], t_tok, t_pair)
        best_f1_th, best_hp_th = tv3.calibrate_thresholds(eval_splits[n]["val"], vp)
        test_f1[n] = tv3.score_predictions(eval_splits[n]["test"], tp, best_f1_th[0], best_f1_th[1])
        test_hp[n] = tv3.score_predictions(eval_splits[n]["test"], tp, best_hp_th[0], best_hp_th[1])
        cals[n] = {"f1": list(best_f1_th), "hp": list(best_hp_th)}
    return {"t_tok": t_tok, "t_pair": t_pair, "thresholds": cals, "test_f1": test_f1, "test_hp": test_hp}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Student v4 (Stage A + Stage B + 50/50 soup)")
    parser.add_argument("--artifacts-dir", type=Path, default=REPO_ROOT)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    tv3.set_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    data_dir = args.artifacts_dir / "data"
    ckpt_dir = args.artifacts_dir / "checkpoints" / "v4"
    tv3.EVAL_DIR = data_dir / "eval"
    tv3.EVAL_PRELABEL_DIR = data_dir / "eval-prelabelled"

    vocab_meta = json.loads((ckpt_dir / "vocab_keep_ids.json").read_text(encoding="utf-8"))
    model_id = vocab_meta["model_id"]
    keep_ids = vocab_meta["keep_ids"]
    unk_orig_id = vocab_meta["unk_token_id"]

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    stage_a_items = load_jsonl_examples(data_dir / "train" / "v4-train.jsonl", tokenizer)
    stage_b_items = load_jsonl_examples(data_dir / "train" / "v4-polish.jsonl", tokenizer)
    eval_splits = tv3.load_eval_splits(tokenizer)
    print(
        f"Stage A rows={len(stage_a_items)} | Stage B rows={len(stage_b_items)} | "
        f"Val sets={len(eval_splits)}",
        flush=True,
    )

    model = PrunedMmBertMwe(
        model_id=model_id,
        keep_ids=keep_ids,
        unk_orig_id=unk_orig_id,
        attn_impl="sdpa",
        dropout=DROPOUT,
    ).to(device)
    meta = {
        "model_id": model_id,
        "keep_ids": keep_ids,
        "unk_orig_id": unk_orig_id,
        "dropout": DROPOUT,
        "inter_phrase_neg_weight": INTER_PHRASE_NEG_WEIGHT,
    }

    t0 = time.perf_counter()
    ckpt_a = ckpt_dir / "best-stageA.pt"
    ckpt_b = ckpt_dir / "best-stageB.pt"
    ckpt_soup = ckpt_dir / "best-soup.pt"

    logs_a = train_stage(
        "stageA",
        model,
        stage_a_items,
        eval_splits,
        pad_id,
        device,
        epochs=STAGE_A_EPOCHS,
        lr_backbone=STAGE_A_LR_BACKBONE,
        lr_heads=STAGE_A_LR_HEADS,
        warmup_ratio=0.10,
        label_smoothing=STAGE_A_LABEL_SMOOTHING,
        out_ckpt=ckpt_a,
        meta=meta,
    )

    sa = torch.load(ckpt_a, map_location=device)
    model.load_state_dict(sa["model_state"])
    logs_b = train_stage(
        "stageB",
        model,
        stage_b_items,
        eval_splits,
        pad_id,
        device,
        epochs=STAGE_B_EPOCHS,
        lr_backbone=STAGE_B_LR_BACKBONE,
        lr_heads=STAGE_B_LR_HEADS,
        warmup_ratio=0.15,
        label_smoothing=STAGE_B_LABEL_SMOOTHING,
        out_ckpt=ckpt_b,
        meta=meta,
    )

    state_a = torch.load(ckpt_a, map_location="cpu")["model_state"]
    state_b = torch.load(ckpt_b, map_location="cpu")["model_state"]
    soup_state = {}
    for k in state_a:
        va, vb = state_a[k], state_b[k]
        if va.is_floating_point():
            soup_state[k] = 0.5 * (va + vb)
        else:
            soup_state[k] = va.clone()
    torch.save({"stage": "soup", "epoch": 1, "model_state": soup_state, **meta}, ckpt_soup)
    total_min = (time.perf_counter() - t0) / 60.0

    results = {}
    for tag, path in [("stageA", ckpt_a), ("stageB", ckpt_b), ("soup", ckpt_soup)]:
        print(f"Evaluating {tag} ({path.name})...", flush=True)
        st = torch.load(path, map_location=device)["model_state"]
        model.load_state_dict(st)
        results[tag] = evaluate_variant(model, eval_splits, pad_id, device)

    (ckpt_dir / "thresholds-v4.json").write_text(
        json.dumps({k: {"t_tok": v["t_tok"], "t_pair": v["t_pair"], "per_lang": v["thresholds"]} for k, v in results.items()}, indent=2),
        encoding="utf-8",
    )
    summary = {
        "train_minutes": total_min,
        "stage_a_examples": len(stage_a_items),
        "stage_b_examples": len(stage_b_items),
        "epoch_logs": logs_a + logs_b,
        "variants": results,
    }
    (ckpt_dir / "results-v4.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Write report side-by-side vs v2 and v3 FP32 results when present.
    v2_path = args.artifacts_dir / "checkpoints" / "v2" / "results-v2.json"
    v3_path = args.artifacts_dir / "checkpoints" / "v3" / "results-v3.json"
    v2 = json.loads(v2_path.read_text(encoding="utf-8")) if v2_path.exists() else None
    v3 = json.loads(v3_path.read_text(encoding="utf-8")) if v3_path.exists() else None

    lines = [
        "# Step 7 Student v4 report (two-stage Sonnet real-book distillation)",
        "",
        f"- Date: {time.strftime('%Y-%m-%d')}",
        f"- Device: `{device}` (total train wall time {total_min:.1f} min)",
        f"- Stage A: {len(stage_a_items):,} rows, {STAGE_A_EPOCHS} epochs, lr=({STAGE_A_LR_BACKBONE}, {STAGE_A_LR_HEADS}), ls={STAGE_A_LABEL_SMOOTHING}, inter_neg={INTER_PHRASE_NEG_WEIGHT}",
        f"- Stage B: {len(stage_b_items):,} rows, {STAGE_B_EPOCHS} epoch, lr=({STAGE_B_LR_BACKBONE}, {STAGE_B_LR_HEADS}), ls={STAGE_B_LABEL_SMOOTHING}",
        "",
        "## Epoch curve (`val`, default thresholds 0.55 and 0.55)",
        "",
        "| Stage | Epoch | Time (s) | Loss | Tok | Pair | Name | Val PARSEME F1 | Val teacher F1 | Val all F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for lg in logs_a + logs_b:
        lines.append(
            f"| `{lg['stage']}` | {lg['epoch']} | {lg['sec']:.1f} | {lg['loss']:.4f} | "
            f"{lg['tok_loss']:.3f} | {lg['pair_loss']:.3f} | {lg['name_loss']:.3f} | "
            f"{lg['val_parseme_f1'] * 100:.1f} | {lg['val_teacher_f1'] * 100:.1f} | {lg['val_all_f1'] * 100:.1f} |"
        )
    lines.extend([
        "",
        "## Frozen test Best-F1: v2 vs v3 vs v4 (`stageA`, `stageB`, `soup`)",
        "",
        "| Eval set | v2 F1 | v3 F1 | v4 stageA | v4 stageB | v4 soup |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name in eval_splits:
        f2 = f"{v2['test_f1'][name]['exact_f1'] * 100:.1f}" if v2 and name in v2.get("test_f1", {}) else "n/a"
        f3 = f"{v3['test_f1'][name]['exact_f1'] * 100:.1f}" if v3 and name in v3.get("test_f1", {}) else "n/a"
        fa = f"{results['stageA']['test_f1'][name]['exact_f1'] * 100:.1f}"
        fb = f"{results['stageB']['test_f1'][name]['exact_f1'] * 100:.1f}"
        fs = f"{results['soup']['test_f1'][name]['exact_f1'] * 100:.1f}"
        lines.append(f"| `{name}` | {f2} | {f3} | {fa} | {fb} | {fs} |")

    report_path = REPO_ROOT / "reports" / "step7-student-v4-report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {report_path}", flush=True)


if __name__ == "__main__":
    main()
