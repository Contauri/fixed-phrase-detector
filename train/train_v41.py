"""Option 3B (vocab-aligned v3 + v4-stageA soup check) + Option 3A (warm-start Student v4.1 from v3)."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from model import PrunedMmBertMwe, compute_loss
import train_v3 as tv3
import train_v4 as tv4

REPO_ROOT = Path(__file__).resolve().parent.parent

EMB_KEY = "backbone.embeddings.tok_embeddings.weight"
MAP_KEY = "orig_to_pruned"

V41_EPOCHS = 2
V41_LR_BACKBONE = 1.0e-5
V41_LR_HEADS = 1.0e-4
V41_WEIGHT_DECAY = 0.02
V41_DROPOUT = 0.15
V41_LABEL_SMOOTHING = 0.02
V41_INTER_PHRASE_NEG_WEIGHT = 4.0
V41_SONNET_NEG_WEIGHT = 1.15
V41_REPLAY_FRACTION = 0.50
V41_BATCH_SIZE = 16
V41_GRAD_ACCUM = 2
V41_SEED = 967


def build_aligned_soup(
    ck_v3: dict,
    ck_v4: dict,
    alpha: float,
) -> tuple[list[int], dict[str, torch.Tensor]]:
    keep3 = [int(x) for x in ck_v3["keep_ids"]]
    keep4 = [int(x) for x in ck_v4["keep_ids"]]
    idx3 = {tid: i for i, tid in enumerate(keep3)}
    idx4 = {tid: i for i, tid in enumerate(keep4)}
    union_keep = sorted(set(keep3) | set(keep4))

    sd3 = ck_v3["model_state"]
    sd4 = ck_v4["model_state"]
    hidden = sd3[EMB_KEY].shape[1]
    merged_emb = torch.empty((len(union_keep), hidden), dtype=sd3[EMB_KEY].dtype)
    for out_i, tid in enumerate(union_keep):
        in3 = idx3.get(tid)
        in4 = idx4.get(tid)
        if in3 is not None and in4 is not None:
            merged_emb[out_i] = alpha * sd3[EMB_KEY][in3] + (1.0 - alpha) * sd4[EMB_KEY][in4]
        elif in3 is not None:
            merged_emb[out_i] = sd3[EMB_KEY][in3]
        else:
            merged_emb[out_i] = sd4[EMB_KEY][in4]

    orig_vocab = sd3[MAP_KEY].shape[0]
    unk_id = int(ck_v3["unk_orig_id"])
    fallback_idx = union_keep.index(unk_id) if unk_id in union_keep else 0
    orig_to_pruned = torch.full((orig_vocab,), fallback_idx, dtype=torch.long)
    orig_to_pruned[torch.tensor(union_keep, dtype=torch.long)] = torch.arange(len(union_keep), dtype=torch.long)

    merged: dict[str, torch.Tensor] = {}
    for k in sd3:
        if k == EMB_KEY:
            merged[k] = merged_emb
        elif k == MAP_KEY:
            merged[k] = orig_to_pruned
        elif sd3[k].is_floating_point():
            merged[k] = alpha * sd3[k] + (1.0 - alpha) * sd4[k]
        else:
            merged[k] = sd3[k].clone()
    return union_keep, merged


def macro_12_f1(res: dict) -> float:
    prim = [n for n in res["test_f1"] if n not in {"en", "pt", "nl"}]
    return sum(res["test_f1"][n]["exact_f1"] for n in prim) / max(1, len(prim)) * 100.0


def hp95_count(res: dict) -> int:
    prim = [n for n in res["test_hp"] if n not in {"en", "pt", "nl"}]
    return sum(1 for n in prim if res["test_hp"][n]["rel_p"] >= 0.95)


def run_aligned_soup_check(
    ck_v3: dict,
    ck_v4: dict,
    eval_splits: dict,
    pad_id: int,
    device: torch.device,
    out_dir: Path,
) -> dict[str, dict]:
    print("=== Option 3B: Vocab-aligned v3 + v4-stageA soup check ===", flush=True)
    results: dict[str, dict] = {}
    best_alpha = None
    best_macro = -1.0
    best_payload = None

    for alpha in (0.5, 0.6):
        union_keep, merged_sd = build_aligned_soup(ck_v3, ck_v4, alpha)
        model = PrunedMmBertMwe(
            model_id=ck_v3["model_id"],
            keep_ids=union_keep,
            unk_orig_id=ck_v3["unk_orig_id"],
            attn_impl="sdpa",
            dropout=0.0,
        ).to(device)
        model.load_state_dict(merged_sd)
        res = tv4.evaluate_variant(model, eval_splits, pad_id, device)
        mf1 = macro_12_f1(res)
        h95 = hp95_count(res)
        key = f"aligned_soup_{int(alpha * 100)}"
        results[key] = res
        print(
            f"[{key}] union_vocab={len(union_keep):,} | Macro12 Best-F1={mf1:.1f} | HP>=95%={h95}/12",
            flush=True,
        )
        if mf1 > best_macro:
            best_macro = mf1
            best_alpha = alpha
            best_payload = (union_keep, merged_sd)
        del model

    if best_payload is not None and best_macro >= 73.5:
        out_path = out_dir / "best-aligned-soup.pt"
        torch.save(
            {
                "stage": f"aligned_soup_{int(best_alpha * 100)}",
                "epoch": 0,
                "model_state": best_payload[1],
                "model_id": ck_v3["model_id"],
                "keep_ids": best_payload[0],
                "unk_orig_id": ck_v3["unk_orig_id"],
                "dropout": V41_DROPOUT,
                "inter_phrase_neg_weight": V41_INTER_PHRASE_NEG_WEIGHT,
            },
            out_path,
        )
        print(f"Saved promising aligned soup ({best_macro:.1f}) -> {out_path}", flush=True)
    else:
        print(
            f"Aligned soup best Macro12 F1={best_macro:.1f} (< 73.5 threshold); not saving checkpoint.",
            flush=True,
        )
    return results


def build_v41_train_jsonl(artifacts_dir: Path, seed: int) -> Path:
    data_dir = artifacts_dir / "data"
    v3_train_path = data_dir / "train" / "v3-train.jsonl"
    sonnet_path = data_dir / "v4" / "sonnet-book-12k-labelled.jsonl"
    out_path = data_dir / "train" / "v41-train.jsonl"

    by_group: dict[tuple[str, str], list[dict]] = defaultdict(list)
    with v3_train_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            by_group[(r["lang"], r["source_kind"])].append(r)

    rng = random.Random(seed)
    replay_rows: list[dict] = []
    for key in sorted(by_group.keys()):
        bucket = list(by_group[key])
        rng.shuffle(bucket)
        keep_n = max(1, int(round(len(bucket) * V41_REPLAY_FRACTION)))
        replay_rows.extend(bucket[:keep_n])

    sonnet_rows: list[dict] = []
    with sonnet_path.open("r", encoding="utf-8") as f:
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
                        {"tokens": toks, "type": p.get("type", "idiom"), "weight": 1.0, "votes": 3}
                    )
            sonnet_rows.append(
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
                    "neg_weight": V41_SONNET_NEG_WEIGHT,
                }
            )

    all_rows = replay_rows + sonnet_rows
    with out_path.open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"Wrote {out_path}: {len(all_rows)} rows (sonnet={len(sonnet_rows)}, v3_replay={len(replay_rows)})",
        flush=True,
    )
    print(f"  per_lang={dict(sorted(Counter(r['lang'] for r in all_rows).items()))}", flush=True)
    return out_path


def average_states(sd_a: dict[str, torch.Tensor], sd_b: dict[str, torch.Tensor], alpha: float = 0.5) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k in sd_a:
        va, vb = sd_a[k], sd_b[k]
        out[k] = (alpha * va + (1.0 - alpha) * vb) if va.is_floating_point() else va.clone()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Option 3B aligned soup check + Option 3A warm-start v4.1")
    parser.add_argument("--artifacts-dir", type=Path, default=REPO_ROOT)
    parser.add_argument("--aligned-soup-only", action="store_true")
    parser.add_argument("--seed", type=int, default=V41_SEED)
    args = parser.parse_args()

    tv3.set_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    data_dir = args.artifacts_dir / "data"
    v3_ckpt_path = args.artifacts_dir / "checkpoints" / "v3" / "best.pt"
    v4_ckpt_path = args.artifacts_dir / "checkpoints" / "v4" / "best-stageA.pt"
    out_dir = args.artifacts_dir / "checkpoints" / "v41"
    out_dir.mkdir(parents=True, exist_ok=True)

    tv3.EVAL_DIR = data_dir / "eval"
    tv3.EVAL_PRELABEL_DIR = data_dir / "eval-prelabelled"

    ck_v3 = torch.load(v3_ckpt_path, map_location="cpu")
    ck_v4 = torch.load(v4_ckpt_path, map_location="cpu")
    tokenizer = AutoTokenizer.from_pretrained(ck_v3["model_id"], local_files_only=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    eval_splits = tv3.load_eval_splits(tokenizer)

    all_results: dict[str, dict] = {}
    all_results.update(run_aligned_soup_check(ck_v3, ck_v4, eval_splits, pad_id, device, out_dir))
    if args.aligned_soup_only:
        return

    print("\n=== Option 3A: Warm-start Student v4.1 from v3/best.pt ===", flush=True)
    train_path = build_v41_train_jsonl(args.artifacts_dir, args.seed)
    train_items = tv4.load_jsonl_examples(train_path, tokenizer)

    keep_ids = ck_v3["keep_ids"]
    unk_orig_id = ck_v3["unk_orig_id"]
    model_id = ck_v3["model_id"]
    meta = {
        "model_id": model_id,
        "keep_ids": keep_ids,
        "unk_orig_id": unk_orig_id,
        "dropout": V41_DROPOUT,
        "inter_phrase_neg_weight": V41_INTER_PHRASE_NEG_WEIGHT,
    }

    model = PrunedMmBertMwe(
        model_id=model_id,
        keep_ids=keep_ids,
        unk_orig_id=unk_orig_id,
        attn_impl="sdpa",
        dropout=V41_DROPOUT,
    ).to(device)
    model.load_state_dict(ck_v3["model_state"])

    backbone_params = list(model.backbone.parameters())
    head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": V41_LR_BACKBONE, "weight_decay": V41_WEIGHT_DECAY},
            {"params": head_params, "lr": V41_LR_HEADS, "weight_decay": V41_WEIGHT_DECAY},
        ]
    )
    steps_per_epoch = math.ceil(len(train_items) / (V41_BATCH_SIZE * V41_GRAD_ACCUM))
    total_steps = steps_per_epoch * V41_EPOCHS
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.10), total_steps)
    loader = DataLoader(
        tv3.MweDataset(train_items),
        batch_size=V41_BATCH_SIZE,
        shuffle=True,
        collate_fn=lambda b: tv3.collate_batch(b, pad_id),
    )

    t0 = time.perf_counter()
    epoch_logs = []
    ep_scores: dict[int, float] = {}
    ep_paths = {1: out_dir / "best-v41-ep1.pt", 2: out_dir / "best-v41-ep2.pt"}

    for epoch in range(1, V41_EPOCHS + 1):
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
                label_smoothing=V41_LABEL_SMOOTHING,
                example_neg_weight=batch["neg_weight"].to(device),
                inter_phrase_neg_weight=V41_INTER_PHRASE_NEG_WEIGHT,
            )
            (loss / V41_GRAD_ACCUM).backward()
            for k in running:
                running[k] += parts[k]
            if step % V41_GRAD_ACCUM == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        ep_sec = time.perf_counter() - ep_t0
        n_b = max(1, len(loader))
        avg = {k: v / n_b for k, v in running.items()}
        mp, mt, mall = tv4.run_eval_epoch(model, eval_splits, pad_id, device)
        ep_scores[epoch] = mall
        epoch_logs.append(
            {
                "epoch": epoch,
                "sec": ep_sec,
                "loss": avg["total"],
                "tok_loss": avg["tok"],
                "pair_loss": avg["pair"],
                "name_loss": avg["name"],
                "val_parseme_f1": mp,
                "val_teacher_f1": mt,
                "val_all_f1": mall,
            }
        )
        print(
            f"[v4.1] Epoch {epoch}/{V41_EPOCHS} ({ep_sec:.1f}s) | loss={avg['total']:.4f} "
            f"(tok={avg['tok']:.3f} pair={avg['pair']:.3f} name={avg['name']:.3f}) | "
            f"val F1 parseme={mp * 100:.1f} teacher={mt * 100:.1f} all={mall * 100:.1f}",
            flush=True,
        )
        torch.save({"stage": f"v41-ep{epoch}", "epoch": epoch, "model_state": model.state_dict(), **meta}, ep_paths[epoch])

    total_min = (time.perf_counter() - t0) / 60.0
    best_ep = 1 if ep_scores[1] >= ep_scores[2] else 2

    sd_ep1 = torch.load(ep_paths[1], map_location="cpu")["model_state"]
    sd_ep2 = torch.load(ep_paths[2], map_location="cpu")["model_state"]
    sd_best = sd_ep1 if best_ep == 1 else sd_ep2

    soup50_path = out_dir / "best-v41-soup50.pt"
    ep12_path = out_dir / "best-v41-ep12.pt"
    torch.save(
        {"stage": "v41-soup50", "epoch": best_ep, "model_state": average_states(ck_v3["model_state"], sd_best, 0.5), **meta},
        soup50_path,
    )
    torch.save(
        {"stage": "v41-ep12", "epoch": 2, "model_state": average_states(sd_ep1, sd_ep2, 0.5), **meta},
        ep12_path,
    )

    for tag, path in [
        ("v41-ep1", ep_paths[1]),
        ("v41-ep2", ep_paths[2]),
        ("v41-soup50", soup50_path),
        ("v41-ep12", ep12_path),
    ]:
        st = torch.load(path, map_location=device)["model_state"]
        model.load_state_dict(st)
        res = tv4.evaluate_variant(model, eval_splits, pad_id, device)
        all_results[tag] = res
        print(
            f"[{tag}] Macro12 Best-F1={macro_12_f1(res):.1f} | HP>=95%={hp95_count(res)}/12",
            flush=True,
        )

    (out_dir / "thresholds-v41.json").write_text(
        json.dumps({k: {"t_tok": v["t_tok"], "t_pair": v["t_pair"], "per_lang": v["thresholds"]} for k, v in all_results.items()}, indent=2),
        encoding="utf-8",
    )
    (out_dir / "results-v41.json").write_text(
        json.dumps(
            {
                "train_minutes": total_min,
                "best_ep": best_ep,
                "train_examples": len(train_items),
                "epoch_logs": epoch_logs,
                "variants": all_results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    v2 = json.loads((args.artifacts_dir / "checkpoints" / "v2" / "results-v2.json").read_text(encoding="utf-8"))
    v3 = json.loads((args.artifacts_dir / "checkpoints" / "v3" / "results-v3.json").read_text(encoding="utf-8"))
    v4 = json.loads((args.artifacts_dir / "checkpoints" / "v4" / "results-v4.json").read_text(encoding="utf-8"))["variants"]["stageA"]

    cols = ["aligned_soup_50", "aligned_soup_60", "v41-ep1", "v41-ep2", "v41-soup50", "v41-ep12"]
    lines = [
        "# Step 8 Student v4.1 report (aligned soup 3B + warm-start from v3 3A)",
        "",
        f"- Date: {time.strftime('%Y-%m-%d')}",
        f"- Device: `{device}` (train wall time {total_min:.1f} min, best epoch {best_ep})",
        f"- Data: 1x Sonnet 12k (`neg_weight={V41_SONNET_NEG_WEIGHT}`) + 50% stratified `v3` replay ({len(train_items):,} total rows)",
        f"- Warm-start: `checkpoints/v3/best.pt`, lr=({V41_LR_BACKBONE}, {V41_LR_HEADS}), ls={V41_LABEL_SMOOTHING}, inter_neg={V41_INTER_PHRASE_NEG_WEIGHT}",
        "",
        "## Epoch curve (`val`, default thresholds 0.55 and 0.55)",
        "",
        "| Epoch | Time (s) | Loss | Tok | Pair | Name | Val PARSEME F1 | Val teacher F1 | Val all F1 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for lg in epoch_logs:
        lines.append(
            f"| {lg['epoch']} | {lg['sec']:.1f} | {lg['loss']:.4f} | {lg['tok_loss']:.3f} | "
            f"{lg['pair_loss']:.3f} | {lg['name_loss']:.3f} | {lg['val_parseme_f1'] * 100:.1f} | "
            f"{lg['val_teacher_f1'] * 100:.1f} | {lg['val_all_f1'] * 100:.1f} |"
        )
    lines.extend([
        "",
        "## Macro summary (12 primary eval sets, FP32)",
        "",
        "| Variant | Macro12 Best-F1 | HP>=95% |",
        "| --- | ---: | ---: |",
        f"| `v2` | {macro_12_f1(v2):.1f} | {hp95_count(v2)}/12 |",
        f"| `v3` | {macro_12_f1(v3):.1f} | {hp95_count(v3)}/12 |",
        f"| `v4A` | {macro_12_f1(v4):.1f} | {hp95_count(v4)}/12 |",
    ])
    for c in cols:
        if c in all_results:
            lines.append(f"| `{c}` | {macro_12_f1(all_results[c]):.1f} | {hp95_count(all_results[c])}/12 |")

    lines.extend([
        "",
        "## Per-set FP32 Best-F1",
        "",
        "| Eval set | v2 | v3 | v4A | " + " | ".join(cols) + " |",
        "| --- | ---: | ---: | ---: | " + " | ".join(["---:"] * len(cols)) + " |",
    ])
    for name in eval_splits:
        f2 = f"{v2['test_f1'][name]['exact_f1'] * 100:.1f}" if name in v2["test_f1"] else "n/a"
        f3 = f"{v3['test_f1'][name]['exact_f1'] * 100:.1f}" if name in v3["test_f1"] else "n/a"
        f4 = f"{v4['test_f1'][name]['exact_f1'] * 100:.1f}" if name in v4["test_f1"] else "n/a"
        vals = [f"{all_results[c]['test_f1'][name]['exact_f1'] * 100:.1f}" if c in all_results else "n/a" for c in cols]
        lines.append(f"| `{name}` | {f2} | {f3} | {f4} | " + " | ".join(vals) + " |")

    report_path = REPO_ROOT / "reports" / "step8-student-v41-report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {report_path}", flush=True)


if __name__ == "__main__":
    main()
