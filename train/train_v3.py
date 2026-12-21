"""Train and calibrate pruned mmBERT-small Student v3 with expanded val splits and finer threshold grid."""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from model import PrunedMmBertMwe, compute_loss, decode_fixed_phrases

MWE_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = MWE_ROOT / "data"
TRAIN_PATH = DATA_DIR / "train" / "v3-train.jsonl"
EVAL_DIR = DATA_DIR / "eval"
EVAL_PRELABEL_DIR = DATA_DIR / "eval-prelabelled"
V2_RESULTS_PATH = MWE_ROOT / "checkpoints" / "v2" / "results-v2.json"
CKPT_DIR = MWE_ROOT / "checkpoints" / "v3"
REPORT_PATH = MWE_ROOT / "reports" / "step5-student-v3-report.md"

APP_LANGUAGES = ["en", "es", "ca", "fr", "de", "it", "pt", "nl", "pl", "sv", "ru", "uk"]
PARSEME_LANGS = {"en", "fr", "pt", "nl", "sv"}
EXTRA_TEACHER_EVALS = ["pt_teacher", "en_teacher", "nl_teacher"]

MAX_SEQ_LEN = 128
BATCH_SIZE = 16
GRAD_ACCUM = 2
EPOCHS = 4
LR_BACKBONE = 2.5e-5
LR_HEADS = 2.5e-4
WEIGHT_DECAY = 0.02
DROPOUT = 0.15
LABEL_SMOOTHING = 0.03
INTER_PHRASE_NEG_WEIGHT = 4.0
SEED = 967

THRESH_GRID = [
    0.35, 0.45, 0.55, 0.65, 0.72, 0.78, 0.84, 0.88, 0.91, 0.93, 0.95,
    0.96, 0.965, 0.97, 0.975, 0.98, 0.985, 0.988, 0.99, 0.992, 0.994, 0.996,
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass
class EncodedExample:
    lang: str
    input_ids: list[int]
    word_spans: list[tuple[int, int]]
    token_ids: list[int]
    fixed_phrases: list[dict]
    names: list[dict]
    masked_phrases: list[dict]
    has_name_labels: bool
    neg_weight: float
    gold_spans: list[tuple[int, ...]]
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
    neg_weight = torch.ones((bsz,), dtype=torch.float32)

    for b, ex in enumerate(batch):
        neg_weight[b] = float(ex.neg_weight)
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

        for mp in ex.masked_phrases:
            idxs = [tid_to_pos[t] for t in mp["tokens"] if t in tid_to_pos]
            for i in idxs:
                fixed_tok_weight[b, i] = 0.0
            for a in range(len(idxs)):
                for c in range(a + 1, len(idxs)):
                    i, j = idxs[a], idxs[c]
                    pair_weight[b, i, j] = 0.0
                    pair_weight[b, j, i] = 0.0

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
        "neg_weight": neg_weight,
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
                    neg_weight=float(r.get("neg_weight", 1.0)),
                    gold_spans=[],
                    gold_disc=[],
                )
            )
    return items


def load_eval_splits(tokenizer) -> dict[str, dict[str, list[EncodedExample]]]:
    out: dict[str, dict[str, list[EncodedExample]]] = {}
    targets = [(lang, lang in PARSEME_LANGS) for lang in APP_LANGUAGES]
    for extra in EXTRA_TEACHER_EVALS:
        if (EVAL_PRELABEL_DIR / f"{extra}.json").exists():
            targets.append((extra, False))

    for name, is_parseme in targets:
        path = (EVAL_DIR / f"{name}.json") if is_parseme else (EVAL_PRELABEL_DIR / f"{name}.json")
        data = json.loads(path.read_text(encoding="utf-8"))
        out[name] = {}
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
                        lang=data.get("lang", name.split("_")[0]),
                        input_ids=input_ids,
                        word_spans=spans,
                        token_ids=kept_tids,
                        fixed_phrases=[],
                        names=[],
                        masked_phrases=[],
                        has_name_labels=False,
                        neg_weight=1.0,
                        gold_spans=gold_spans,
                        gold_disc=gold_disc,
                    )
                )
            out[name][split] = exs
    return out


@torch.no_grad()
def predict_logits(
    model: PrunedMmBertMwe,
    examples: list[EncodedExample],
    pad_id: int,
    device: torch.device,
    batch_size: int = 32,
) -> list[tuple[np.ndarray, np.ndarray]]:
    model.eval()
    loader = DataLoader(
        MweDataset(examples),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_batch(b, pad_id),
    )
    preds: list[tuple[np.ndarray, np.ndarray]] = []
    for batch in loader:
        tok_logits, pair_logits = model(
            batch["input_ids"].to(device),
            batch["attention_mask"].to(device),
            batch["word_pool"].to(device),
        )
        tok_np = tok_logits[:, :, 0].cpu().numpy()
        pair_np = pair_logits.cpu().numpy()
        for idx, ex in enumerate(batch["examples"]):
            w_len = len(ex.word_spans)
            preds.append((tok_np[idx, :w_len].copy(), pair_np[idx, :w_len, :w_len].copy()))
    return preds


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def apply_temperature(
    logits_list: list[tuple[np.ndarray, np.ndarray]],
    t_tok: float,
    t_pair: float,
) -> list[tuple[list[float], list[list[float]]]]:
    out = []
    for tl, pl in logits_list:
        out.append((sigmoid_np(tl / t_tok).tolist(), sigmoid_np(pl / t_pair).tolist()))
    return out


def fit_temperature(
    eval_splits: dict[str, dict[str, list[EncodedExample]]],
    val_logits_by_name: dict[str, list[tuple[np.ndarray, np.ndarray]]],
) -> tuple[float, float]:
    tok_l_all: list[float] = []
    tok_y_all: list[float] = []
    pair_l_all: list[float] = []
    pair_y_all: list[float] = []

    for name, exs in eval_splits.items():
        if name in EXTRA_TEACHER_EVALS:
            continue
        for ex, (tl, pl) in zip(exs["val"], val_logits_by_name[name]):
            tid_to_pos = {tid: pos for pos, tid in enumerate(ex.token_ids)}
            w_len = len(ex.word_spans)
            ty = np.zeros(w_len, dtype=np.float32)
            py = np.zeros((w_len, w_len), dtype=np.float32)
            for g in ex.gold_spans:
                idxs = [tid_to_pos[t] for t in g if t in tid_to_pos]
                for i in idxs:
                    ty[i] = 1.0
                for a in range(len(idxs)):
                    for c in range(a + 1, len(idxs)):
                        py[idxs[a], idxs[c]] = 1.0
            tok_l_all.extend(tl.tolist())
            tok_y_all.extend(ty.tolist())
            for i in range(w_len):
                for j in range(i + 1, w_len):
                    pair_l_all.append(float(pl[i, j]))
                    pair_y_all.append(float(py[i, j]))

    tl_t = torch.tensor(tok_l_all, dtype=torch.float32)
    ty_t = torch.tensor(tok_y_all, dtype=torch.float32)
    pl_t = torch.tensor(pair_l_all, dtype=torch.float32)
    py_t = torch.tensor(pair_y_all, dtype=torch.float32)

    grid = [round(0.5 + 0.1 * i, 2) for i in range(36)]
    best_tok = min(grid, key=lambda t: float(F.binary_cross_entropy_with_logits(tl_t / t, ty_t).item()))
    best_pair = min(grid, key=lambda t: float(F.binary_cross_entropy_with_logits(pl_t / t, py_t).item()))
    return best_tok, best_pair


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
    val_gold = sum(len(ex.gold_spans) for ex in val_examples)
    min_pred = 10 if val_gold >= 60 else (5 if val_gold >= 20 else 3)

    best_f1 = (-1.0, (0.55, 0.55))
    best_hp_floor = ((-1.0, -1.0), None)
    best_hp_5 = ((-1.0, -1.0), None)
    best_hp_3 = ((-1.0, -1.0), None)
    best_hp_any = ((-1.0, -1.0), (0.92, 0.92))

    for tt in THRESH_GRID:
        for pt in THRESH_GRID:
            s = score_predictions(val_examples, val_probs, tt, pt)
            if s["exact_f1"] > best_f1[0]:
                best_f1 = (s["exact_f1"], (tt, pt))
            rk = (s["exact_r"], s["exact_f1"])
            if s["pred"] >= min_pred and s["rel_p"] >= 0.95 and rk > best_hp_floor[0]:
                best_hp_floor = (rk, (tt, pt))
            if s["pred"] >= 5 and s["rel_p"] >= 0.95 and rk > best_hp_5[0]:
                best_hp_5 = (rk, (tt, pt))
            if s["pred"] >= 3 and s["rel_p"] >= 0.95 and rk > best_hp_3[0]:
                best_hp_3 = (rk, (tt, pt))
            if s["pred"] >= 3 and (s["rel_p"], s["exact_r"]) > best_hp_any[0]:
                best_hp_any = ((s["rel_p"], s["exact_r"]), (tt, pt))

    hp = best_hp_floor[1] or best_hp_5[1] or best_hp_3[1] or best_hp_any[1]
    return best_f1[1], hp


def fmt_pct(v: float) -> str:
    return f"{v * 100:.1f}%"


def main() -> None:
    set_seed(SEED)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    vocab_meta = json.loads((CKPT_DIR / "vocab_keep_ids.json").read_text(encoding="utf-8"))
    model_id = vocab_meta["model_id"]
    keep_ids = vocab_meta["keep_ids"]
    unk_orig_id = vocab_meta["unk_token_id"]

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    train_items = load_train_examples(tokenizer)
    eval_splits = load_eval_splits(tokenizer)
    val_sizes = {n: len(d["val"]) for n, d in eval_splits.items()}
    print(f"Train examples: {len(train_items)} | Val sizes: {val_sizes}", flush=True)

    model = PrunedMmBertMwe(
        model_id=model_id,
        keep_ids=keep_ids,
        unk_orig_id=unk_orig_id,
        attn_impl="sdpa",
        dropout=DROPOUT,
    ).to(device)

    pruned_params = sum(p.numel() for p in model.parameters())
    print(
        f"Params: {pruned_params:,} pruned (vocab {vocab_meta['pruned_vocab_size']:,}, "
        f"min_freq={vocab_meta['min_freq']}, val_oov={vocab_meta['val_oov_rate'] * 100:.3f}%)",
        flush=True,
    )

    backbone_params = list(model.backbone.parameters())
    head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": LR_BACKBONE, "weight_decay": WEIGHT_DECAY},
            {"params": head_params, "lr": LR_HEADS, "weight_decay": WEIGHT_DECAY},
        ]
    )
    steps_per_epoch = math.ceil(len(train_items) / (BATCH_SIZE * GRAD_ACCUM))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, int(steps_per_epoch * EPOCHS * 0.1), steps_per_epoch * EPOCHS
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
                label_smoothing=LABEL_SMOOTHING,
                example_neg_weight=batch["neg_weight"].to(device),
                inter_phrase_neg_weight=INTER_PHRASE_NEG_WEIGHT,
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

        parseme_f1s = []
        teacher_f1s = []
        for lang in APP_LANGUAGES:
            vl = predict_logits(model, eval_splits[lang]["val"], pad_id, device)
            vp = apply_temperature(vl, 1.0, 1.0)
            sc = score_predictions(eval_splits[lang]["val"], vp, 0.55, 0.55)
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
                    "dropout": DROPOUT,
                    "inter_phrase_neg_weight": INTER_PHRASE_NEG_WEIGHT,
                },
                best_ckpt_path,
            )

    total_train_min = (time.perf_counter() - t_start) / 60.0
    print(f"Best epoch {best_epoch} (val all F1={best_score * 100:.1f}); fitting temperature scaling...", flush=True)
    ckpt = torch.load(best_ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])

    val_logits_map = {name: predict_logits(model, d["val"], pad_id, device) for name, d in eval_splits.items()}
    test_logits_map = {name: predict_logits(model, d["test"], pad_id, device) for name, d in eval_splits.items()}
    t_tok, t_pair = fit_temperature(eval_splits, val_logits_map)
    print(f"Fitted temperatures: T_tok={t_tok:.2f}, T_pair={t_pair:.2f}", flush=True)

    test_f1_results: dict[str, dict] = {}
    test_hp_results: dict[str, dict] = {}
    calibrations: dict[str, dict] = {}
    for name in eval_splits:
        val_probs = apply_temperature(val_logits_map[name], t_tok, t_pair)
        test_probs = apply_temperature(test_logits_map[name], t_tok, t_pair)
        best_f1_th, best_hp_th = calibrate_thresholds(eval_splits[name]["val"], val_probs)
        test_f1_results[name] = score_predictions(eval_splits[name]["test"], test_probs, best_f1_th[0], best_f1_th[1])
        test_hp_results[name] = score_predictions(eval_splits[name]["test"], test_probs, best_hp_th[0], best_hp_th[1])
        calibrations[name] = {"f1": list(best_f1_th), "hp": list(best_hp_th)}

    fp32_mb = best_ckpt_path.stat().st_size / (1024 * 1024)
    (CKPT_DIR / "thresholds-v3.json").write_text(
        json.dumps({"t_tok": t_tok, "t_pair": t_pair, "per_lang": calibrations}, indent=2),
        encoding="utf-8",
    )

    v2 = json.loads(V2_RESULTS_PATH.read_text(encoding="utf-8")) if V2_RESULTS_PATH.exists() else None
    summary = {
        "best_epoch": best_epoch,
        "train_minutes": total_train_min,
        "train_examples": len(train_items),
        "pruned_params": pruned_params,
        "orig_vocab": vocab_meta["orig_vocab_size"],
        "pruned_vocab": vocab_meta["pruned_vocab_size"],
        "min_freq": vocab_meta["min_freq"],
        "val_oov_rate": vocab_meta["val_oov_rate"],
        "fp32_ckpt_mb": fp32_mb,
        "inter_phrase_neg_weight": INTER_PHRASE_NEG_WEIGHT,
        "t_tok": t_tok,
        "t_pair": t_pair,
        "val_sizes": val_sizes,
        "epoch_logs": epoch_logs,
        "test_f1": test_f1_results,
        "test_hp": test_hp_results,
    }
    (CKPT_DIR / "results-v3.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines: list[str] = []
    lines.append("# Step 5 Student v3 report (`mmBERT-small`, active-10.5k, expanded val calibration)")
    lines.append("")
    lines.append(f"- Date: {time.strftime('%Y-%m-%d')}")
    lines.append(f"- Device: `{device}` (training wall time {total_train_min:.1f} min for {EPOCHS} epochs, best epoch {best_epoch})")
    lines.append(f"- Training set: {len(train_items):,} examples (pilot 12k, active-8k, active-24k, active-10.5k, clean PARSEME train, with `en` PARSEME negative weight 0.25)")
    lines.append(f"- Validation calibration: expanded to 250 sentences for `es`, `ca`, `it`, `pt_teacher`, `nl_teacher`, and `en_teacher` with finer threshold grid through `0.996`")
    lines.append(f"- Regularization and loss: dropout {DROPOUT}, label smoothing {LABEL_SMOOTHING}, weight decay {WEIGHT_DECAY}, inter-phrase negative weight {INTER_PHRASE_NEG_WEIGHT}")
    lines.append(f"- Decoder: average and min-linkage cluster merging (`min_cross >= pair_thresh * 0.70`, `mean_cross >= pair_thresh`)")
    lines.append(f"- Post-hoc temperature scaling: `T_tok={t_tok:.2f}`, `T_pair={t_pair:.2f}`")
    lines.append(f"- Vocabulary pruning: {vocab_meta['pruned_vocab_size']:,} of {vocab_meta['orig_vocab_size']:,} tokens (`min_freq={vocab_meta['min_freq']}`, val OOV {vocab_meta['val_oov_rate'] * 100:.3f}%)")
    lines.append(f"- Parameters: {pruned_params:,} pruned ({fp32_mb:.1f} MB FP32 checkpoint)")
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
    lines.append("## Frozen test comparison: Student v3 FP32 vs Student v2 FP32 (best F1 operating point)")
    lines.append("")
    lines.append("| Eval set | Kind | v2 F1 | v3 F1 | Delta | v3 Exact P | v3 Exact R | v3 Rel P | Cont R | Disc R |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name in list(eval_splits.keys()):
        s3 = test_f1_results[name]
        kind = "PARSEME gold" if name in PARSEME_LANGS else "Teacher consensus"
        v2_f1_str = "n/a"
        delta_str = "n/a"
        if v2 and name in v2.get("test_f1", {}):
            v2_f1 = v2["test_f1"][name]["exact_f1"] * 100
            d = s3["exact_f1"] * 100 - v2_f1
            v2_f1_str = f"{v2_f1:.1f}"
            delta_str = f"{d:+.1f}"
        lines.append(
            f"| `{name}` | {kind} | {v2_f1_str} | {s3['exact_f1'] * 100:.1f} | {delta_str} | "
            f"{fmt_pct(s3['exact_p'])} | {fmt_pct(s3['exact_r'])} | {fmt_pct(s3['rel_p'])} | "
            f"{fmt_pct(s3['cont_r'])} | {fmt_pct(s3['disc_r'])} |"
        )
    lines.append("")
    lines.append("## Frozen test results: high-precision operating point (>=95% val relaxed P)")
    lines.append("")
    lines.append("| Eval set | Kind | Thresholds (tok, pair) | Pred of gold | Exact P | Exact R | Exact F1 | Relaxed P | Cont R | Disc R |")
    lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name in list(eval_splits.keys()):
        s = test_hp_results[name]
        kind = "PARSEME gold" if name in PARSEME_LANGS else "Teacher consensus"
        lines.append(
            f"| `{name}` | {kind} | ({s['tok_thresh']:.3f}, {s['pair_thresh']:.3f}) | {s['pred']} of {s['gold']} | "
            f"{fmt_pct(s['exact_p'])} | {fmt_pct(s['exact_r'])} | {s['exact_f1'] * 100:.1f} | "
            f"{fmt_pct(s['rel_p'])} | {fmt_pct(s['cont_r'])} | {fmt_pct(s['disc_r'])} |"
        )
    lines.append("")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
