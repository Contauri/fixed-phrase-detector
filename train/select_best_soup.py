"""Build 50/50 Model Soup (v2 + v3), export INT8 LiteRT, and compare v2 vs v3 vs soup in raw logit space."""

from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

import litert_torch
from litert_quantizer import recipe
from litert_quantizer.quantizer import Quantizer
from ai_edge_litert.interpreter import Interpreter

from model import PrunedMmBertMwe, decode_fixed_phrases
from train_v3 import APP_LANGUAGES, EXTRA_TEACHER_EVALS, PARSEME_LANGS
from export_litert_v3 import FixedShapeWrapper, make_fixed_inputs, run_litert_logits, sigmoid

MWE_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = MWE_ROOT / "data"
EVAL_DIR = DATA_DIR / "eval"
EVAL_PRELABEL_DIR = DATA_DIR / "eval-prelabelled"
CKPT_ROOT = MWE_ROOT / "checkpoints"
V2_DIR = CKPT_ROOT / "v2"
V3_DIR = CKPT_ROOT / "v3"
SOUP_DIR = CKPT_ROOT / "soup"
SHIP_DIR = CKPT_ROOT / "ship"
REPORT_PATH = MWE_ROOT / "reports" / "step5-model-selection-report.md"

SEQ_LEN = 80
MAX_WORDS = 48

PRIMARY_12 = [
    "es", "ca", "fr", "de", "it", "pl", "sv", "ru", "uk",
    "en_teacher", "pt_teacher", "nl_teacher",
]
APP_LANG_MAP = {
    "en": "en_teacher",
    "es": "es",
    "ca": "ca",
    "fr": "fr",
    "de": "de",
    "it": "it",
    "pt": "pt_teacher",
    "nl": "nl_teacher",
    "pl": "pl",
    "sv": "sv",
    "ru": "ru",
    "uk": "uk",
}

TOK_LOGIT_GRID = [
    -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.4, 2.8, 3.2, 3.6, 4.0,
    4.4, 4.7, 5.0, 5.3, 5.6, 5.9, 6.2, 6.5, 6.8, 7.2, 7.6,
]
PAIR_LOGIT_GRID = [-0.6, 0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5]


def sig_scalar(x: float) -> float:
    x = max(-30.0, min(30.0, x))
    return 1.0 / (1.0 + math.exp(-x))


def build_and_export_soup() -> tuple[Path, float, float]:
    SOUP_DIR.mkdir(parents=True, exist_ok=True)
    soup_pt = SOUP_DIR / "best.pt"
    soup_fp32 = SOUP_DIR / "mwe_student_soup_fp32.tflite"
    soup_int8 = SOUP_DIR / "mwe_student_soup_int8.tflite"

    c2 = torch.load(V2_DIR / "best.pt", map_location="cpu")
    c3 = torch.load(V3_DIR / "best.pt", map_location="cpu")
    s2 = c2["model_state"]
    s3 = c3["model_state"]

    keep2: list[int] = list(c2["keep_ids"])
    keep3: list[int] = list(c3["keep_ids"])
    model_id = c3["model_id"]
    unk_orig_id = c3["unk_orig_id"]
    orig_vocab = int(s3["orig_to_pruned"].numel())

    keep_union = sorted(set(keep2) | set(keep3))
    idx2_map = {oid: i for i, oid in enumerate(keep2)}
    idx3_map = {oid: i for i, oid in enumerate(keep3)}

    # Locate the pruned input embedding weight tensor programmatically by shape.
    emb_keys = [
        k for k, v in s2.items()
        if v.ndim == 2 and v.shape[0] == len(keep2) and k in s3 and s3[k].ndim == 2 and s3[k].shape[0] == len(keep3)
    ]
    assert len(emb_keys) == 1, f"Expected exactly 1 pruned embedding key, found {emb_keys}"
    emb_key = emb_keys[0]
    print(f"Building 50/50 soup: emb_key={emb_key}, v2={len(keep2)}, v3={len(keep3)}, union={len(keep_union)}", flush=True)

    hidden = s2[emb_key].shape[1]
    emb2 = s2[emb_key].float()
    emb3 = s3[emb_key].float()
    emb_union = torch.empty((len(keep_union), hidden), dtype=emb2.dtype)
    for ui, oid in enumerate(keep_union):
        i2 = idx2_map.get(oid)
        i3 = idx3_map.get(oid)
        if i2 is not None and i3 is not None:
            emb_union[ui] = 0.5 * (emb2[i2] + emb3[i3])
        elif i2 is not None:
            emb_union[ui] = emb2[i2]
        else:
            emb_union[ui] = emb3[i3]

    fallback_idx = keep_union.index(unk_orig_id) if unk_orig_id in keep_union else 0
    orig_to_pruned = torch.full((orig_vocab,), fallback_idx, dtype=torch.long)
    orig_to_pruned[torch.tensor(keep_union, dtype=torch.long)] = torch.arange(len(keep_union), dtype=torch.long)

    soup_state: dict[str, torch.Tensor] = {}
    for k in s3:
        if k == emb_key:
            soup_state[k] = emb_union.to(s3[k].dtype)
        elif k == "orig_to_pruned":
            soup_state[k] = orig_to_pruned
        elif s3[k].is_floating_point():
            soup_state[k] = (0.5 * s2[k].float() + 0.5 * s3[k].float()).to(s3[k].dtype)
        else:
            soup_state[k] = s3[k].clone()

    torch.save(
        {
            "epoch": "soup_v2_v3_50_50",
            "model_state": soup_state,
            "model_id": model_id,
            "keep_ids": keep_union,
            "unk_orig_id": unk_orig_id,
            "dropout": 0.0,
        },
        soup_pt,
    )

    tokenizer = AutoTokenizer.from_pretrained(str(V3_DIR / "tokenizer"))
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    model = PrunedMmBertMwe(
        model_id=model_id,
        keep_ids=keep_union,
        unk_orig_id=unk_orig_id,
        attn_impl="eager",
        dropout=0.0,
    ).cpu().eval()
    model.load_state_dict(soup_state)
    wrapper = FixedShapeWrapper(model).eval()

    sample_inputs = (
        torch.full((1, SEQ_LEN), pad_id, dtype=torch.long),
        torch.ones((1, SEQ_LEN), dtype=torch.long),
        torch.zeros((1, MAX_WORDS, SEQ_LEN), dtype=torch.float32),
    )

    print("Exporting soup to LiteRT FP32 then dynamic INT8...", flush=True)
    t0 = time.perf_counter()
    edge_model = litert_torch.convert(wrapper, sample_inputs)
    edge_model.export(str(soup_fp32))
    fp32_mb = soup_fp32.stat().st_size / (1024 * 1024)
    print(f"Exported soup FP32: {fp32_mb:.2f} MB in {time.perf_counter() - t0:.1f}s", flush=True)

    t1 = time.perf_counter()
    qt = Quantizer(str(soup_fp32), quantization_recipe=recipe.dynamic_wi8_afp32())
    qt.quantize(serialize_to_path=str(soup_int8))
    int8_mb = soup_int8.stat().st_size / (1024 * 1024)
    print(f"Exported soup INT8: {int8_mb:.2f} MB in {time.perf_counter() - t1:.1f}s", flush=True)
    return soup_int8, fp32_mb, int8_mb


def score_raw_logits(
    items: list[dict],
    logits_list: list[tuple[np.ndarray, np.ndarray]],
    tok_logit: float,
    pair_logit: float,
) -> dict:
    tt = sig_scalar(tok_logit)
    pt = sig_scalar(pair_logit)
    gt = 0
    pred_n = 0
    ex = 0
    rel = 0
    for it, (tl, pl) in zip(items, logits_list):
        golds = it["golds"]
        gt += len(golds)
        tp = sigmoid(tl).tolist()
        pp = sigmoid(pl).tolist()
        preds = decode_fixed_phrases(tp, pp, it["token_ids"], tt, pt)
        pred_n += len(preds)
        matched = set()
        for p in preds:
            found = -1
            for gi, g in enumerate(golds):
                if gi not in matched and p == g:
                    found = gi
                    break
            if found >= 0:
                matched.add(found)
                ex += 1
                rel += 1
            elif any(len(set(p).intersection(g)) >= 2 for g in golds):
                rel += 1
    p_ex = ex / pred_n if pred_n else 0.0
    r_ex = ex / gt if gt else 0.0
    f1 = (2 * p_ex * r_ex / (p_ex + r_ex)) if (p_ex + r_ex) else 0.0
    p_rel = rel / pred_n if pred_n else 0.0
    return {
        "pred": pred_n,
        "gold": gt,
        "exact_tp": ex,
        "exact_p": p_ex,
        "exact_r": r_ex,
        "exact_f1": f1,
        "rel_p": p_rel,
        "tok_logit": tok_logit,
        "pair_logit": pair_logit,
        "tok_prob": tt,
        "pair_prob": pt,
    }


def calibrate_logit_space(
    val_items: list[dict],
    val_logits: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[tuple[float, float], tuple[float, float]]:
    val_gold = sum(len(it["golds"]) for it in val_items)
    min_pred = 10 if val_gold >= 60 else (5 if val_gold >= 20 else 3)
    probs = [(sigmoid(tl).tolist(), sigmoid(pl).tolist()) for tl, pl in val_logits]

    best_f1 = (-1.0, (0.5, 0.4))
    best_hp_floor = ((-1.0, -1.0), None)
    best_hp_5 = ((-1.0, -1.0), None)
    best_hp_3 = ((-1.0, -1.0), None)
    best_hp_any = ((-1.0, -1.0), (3.2, 0.4))

    for t_l in TOK_LOGIT_GRID:
        tt = sig_scalar(t_l)
        for p_l in PAIR_LOGIT_GRID:
            pt = sig_scalar(p_l)
            gt = 0
            pred_n = 0
            ex = 0
            rel = 0
            for it, (tp, pp) in zip(val_items, probs):
                golds = it["golds"]
                gt += len(golds)
                preds = decode_fixed_phrases(tp, pp, it["token_ids"], tt, pt)
                pred_n += len(preds)
                matched = set()
                for p in preds:
                    found = -1
                    for gi, g in enumerate(golds):
                        if gi not in matched and p == g:
                            found = gi
                            break
                    if found >= 0:
                        matched.add(found)
                        ex += 1
                        rel += 1
                    elif any(len(set(p).intersection(g)) >= 2 for g in golds):
                        rel += 1
            p_ex = ex / pred_n if pred_n else 0.0
            r_ex = ex / gt if gt else 0.0
            f1 = (2 * p_ex * r_ex / (p_ex + r_ex)) if (p_ex + r_ex) else 0.0
            p_rel = rel / pred_n if pred_n else 0.0
            rk = (r_ex, f1)
            if f1 > best_f1[0]:
                best_f1 = (f1, (t_l, p_l))
            if pred_n >= min_pred and p_rel >= 0.95 and rk > best_hp_floor[0]:
                best_hp_floor = (rk, (t_l, p_l))
            if pred_n >= 5 and p_rel >= 0.95 and rk > best_hp_5[0]:
                best_hp_5 = (rk, (t_l, p_l))
            if pred_n >= 3 and p_rel >= 0.95 and rk > best_hp_3[0]:
                best_hp_3 = (rk, (t_l, p_l))
            if pred_n >= 3 and (p_rel, r_ex) > best_hp_any[0]:
                best_hp_any = ((p_rel, r_ex), (t_l, p_l))

    hp = best_hp_floor[1] or best_hp_5[1] or best_hp_3[1] or best_hp_any[1]
    return best_f1[1], hp


def evaluate_candidate(
    name: str,
    tflite_path: Path,
    eval_items: dict[str, dict[str, list[dict]]],
) -> dict:
    interp_8 = Interpreter(model_path=str(tflite_path), num_threads=8)
    interp_8.allocate_tensors()
    in_8, out_8 = interp_8.get_input_details(), interp_8.get_output_details()

    val_logits: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    test_logits: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    times_8t: list[float] = []
    for ename in eval_items:
        vl, _ = run_litert_logits(interp_8, in_8, out_8, eval_items[ename]["val"])
        tl, tm = run_litert_logits(interp_8, in_8, out_8, eval_items[ename]["test"])
        val_logits[ename] = vl
        test_logits[ename] = tl
        times_8t.extend(tm)

    interp_1 = Interpreter(model_path=str(tflite_path), num_threads=1)
    interp_1.allocate_tensors()
    in_1, out_1 = interp_1.get_input_details(), interp_1.get_output_details()
    bench = (eval_items["uk"]["test"] + eval_items["nl"]["test"])[:200]
    run_litert_logits(interp_1, in_1, out_1, bench[:5])
    _, times_1t = run_litert_logits(interp_1, in_1, out_1, bench)

    times_8t.sort()
    times_1t.sort()
    p50_8t = times_8t[int(len(times_8t) * 0.50)]
    p95_8t = times_8t[min(len(times_8t) - 1, int(len(times_8t) * 0.95))]
    p50_1t = times_1t[int(len(times_1t) * 0.50)]
    p95_1t = times_1t[min(len(times_1t) - 1, int(len(times_1t) * 0.95))]

    per_lang_cal: dict[str, dict] = {}
    test_f1: dict[str, dict] = {}
    test_hp: dict[str, dict] = {}
    for ename in eval_items:
        (f_tl, f_pl), (h_tl, h_pl) = calibrate_logit_space(eval_items[ename]["val"], val_logits[ename])
        per_lang_cal[ename] = {
            "f1": [sig_scalar(f_tl), sig_scalar(f_pl)],
            "f1_logits": [f_tl, f_pl],
            "hp": [sig_scalar(h_tl), sig_scalar(h_pl)],
            "hp_logits": [h_tl, h_pl],
        }
        test_f1[ename] = score_raw_logits(eval_items[ename]["test"], test_logits[ename], f_tl, f_pl)
        test_hp[ename] = score_raw_logits(eval_items[ename]["test"], test_logits[ename], h_tl, h_pl)

    # Summary over 12 primary evaluation sets.
    macro_f1 = float(np.mean([test_f1[k]["exact_f1"] for k in PRIMARY_12]))
    n_ge95 = sum(1 for k in PRIMARY_12 if test_hp[k]["rel_p"] >= 0.95)
    min_hp_rel_p = min(test_hp[k]["rel_p"] for k in PRIMARY_12)
    mean_hp_r = float(np.mean([test_hp[k]["exact_r"] for k in PRIMARY_12]))
    mean_hp_f1 = float(np.mean([test_hp[k]["exact_f1"] for k in PRIMARY_12]))
    min_hp_pred = min(test_hp[k]["pred"] for k in PRIMARY_12)
    size_mb = tflite_path.stat().st_size / (1024 * 1024)

    print(
        f"[{name:4s}] size={size_mb:.2f}MB | 8t={p50_8t:.1f}ms 1t={p50_1t:.1f}ms | "
        f"macroF1={macro_f1*100:.1f} | HP>=95%: {n_ge95}/12 | minRelP={min_hp_rel_p*100:.1f}% | "
        f"meanHP_R={mean_hp_r*100:.1f}% | meanHP_F1={mean_hp_f1*100:.1f} | minPred={min_hp_pred}",
        flush=True,
    )
    return {
        "name": name,
        "tflite_path": str(tflite_path),
        "size_mb": size_mb,
        "latency_8t_ms": {"p50": p50_8t, "p95": p95_8t, "n": len(times_8t)},
        "latency_1t_ms": {"p50": p50_1t, "p95": p95_1t, "n": len(times_1t)},
        "summary_12": {
            "macro_f1": macro_f1,
            "n_hp_ge95": n_ge95,
            "min_hp_rel_p": min_hp_rel_p,
            "mean_hp_r": mean_hp_r,
            "mean_hp_f1": mean_hp_f1,
            "min_hp_pred": min_hp_pred,
        },
        "per_lang_cal": per_lang_cal,
        "test_f1": test_f1,
        "test_hp": test_hp,
    }


def fmt_pct(v: float) -> str:
    return f"{v * 100:.1f}%"


def main() -> None:
    soup_int8, _, _ = build_and_export_soup()

    tokenizer = AutoTokenizer.from_pretrained(str(V3_DIR / "tokenizer"))
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    targets = [(lang, lang in PARSEME_LANGS) for lang in APP_LANGUAGES]
    for extra in EXTRA_TEACHER_EVALS:
        if (EVAL_PRELABEL_DIR / f"{extra}.json").exists():
            targets.append((extra, False))

    eval_items: dict[str, dict[str, list[dict]]] = {}
    for ename, is_parseme in targets:
        path = (EVAL_DIR / f"{ename}.json") if is_parseme else (EVAL_PRELABEL_DIR / f"{ename}.json")
        data = json.loads(path.read_text(encoding="utf-8"))
        eval_items[ename] = {
            "val": make_fixed_inputs(tokenizer, data.get("val", []), pad_id),
            "test": make_fixed_inputs(tokenizer, data.get("test", []), pad_id),
        }

    candidates = [
        ("v2", V2_DIR / "mwe_student_v2_int8.tflite"),
        ("v3", V3_DIR / "mwe_student_v3_int8.tflite"),
        ("soup", soup_int8),
    ]
    results = {name: evaluate_candidate(name, path, eval_items) for name, path in candidates}

    # Pick winner: disqualify candidates that collapse any primary set to < 3 HP predictions,
    # then rank by (n_hp_ge95, rounded mean_hp_f1, macro_f1, min_hp_rel_p, mean_hp_r).
    viable = [r for r in results.values() if r["summary_12"]["min_hp_pred"] >= 3]
    pool = viable if viable else list(results.values())
    winner = max(
        pool,
        key=lambda r: (
            r["summary_12"]["n_hp_ge95"],
            round(r["summary_12"]["mean_hp_f1"] * 100, 1) + round(r["summary_12"]["macro_f1"] * 100, 1),
            r["summary_12"]["min_hp_rel_p"],
            r["summary_12"]["mean_hp_r"],
        ),
    )
    print(f"\nSelected winner: {winner['name']} ({winner['tflite_path']})", flush=True)

    # Stage winning model into checkpoints/ship/.
    SHIP_DIR.mkdir(parents=True, exist_ok=True)
    ship_tflite = SHIP_DIR / "mwe_student_int8.tflite"
    shutil.copy2(winner["tflite_path"], ship_tflite)

    ship_thresholds = {
        "winner": winner["name"],
        "seq_len": SEQ_LEN,
        "max_words": MAX_WORDS,
        "t_tok": 1.0,
        "t_pair": 1.0,
        "app_lang_map": APP_LANG_MAP,
        "per_lang": winner["per_lang_cal"],
    }
    (SHIP_DIR / "thresholds.json").write_text(json.dumps(ship_thresholds, indent=2), encoding="utf-8")

    ship_meta = {
        "winner": winner["name"],
        "size_mb": winner["size_mb"],
        "latency_8t_ms": winner["latency_8t_ms"],
        "latency_1t_ms": winner["latency_1t_ms"],
        "summary_12": winner["summary_12"],
        "test_f1": winner["test_f1"],
        "test_hp": winner["test_hp"],
    }
    (SHIP_DIR / "meta.json").write_text(json.dumps(ship_meta, indent=2), encoding="utf-8")

    # Write clean report.
    lines = [
        "# Step 5 model selection report (Student v2 vs Student v3 vs 50-50 soup, INT8 logit calibration)",
        "",
        f"- Date: {time.strftime('%Y-%m-%d')}",
        f"- Selected winner: **`{winner['name']}`** (staged to `ml/mwe/checkpoints/ship/mwe_student_int8.tflite`, {winner['size_mb']:.2f} MB)",
        f"- Fixed input shape: `[1, {SEQ_LEN}]`, `MAX_WORDS={MAX_WORDS}`",
        "- Calibration: raw logit space (`T_tok=1.0`, `T_pair=1.0`, `TOK_LOGIT_GRID` from `-0.5` to `7.6`, `PAIR_LOGIT_GRID` from `-0.6` to `4.5`) on the same expanded `val` splits (250 rows for `es`, `ca`, `it`, `pt_teacher`, `nl_teacher`, and `en_teacher`)",
        "",
        "## Summary across the 12 primary eval sets",
        "",
        "| Model | Size (MB) | 8t p50 (ms) | 1t p50 (ms) | Macro Best-F1 | HP >=95% | Min HP RelP | Mean HP R | Mean HP F1 | Min HP pred |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ("v2", "v3", "soup"):
        r = results[name]
        s = r["summary_12"]
        tag = f"`{name}` (winner)" if name == winner["name"] else f"`{name}`"
        lines.append(
            f"| {tag} | {r['size_mb']:.2f} | {r['latency_8t_ms']['p50']:.1f} | {r['latency_1t_ms']['p50']:.1f} | "
            f"{s['macro_f1']*100:.1f} | {s['n_hp_ge95']} of 12 | {fmt_pct(s['min_hp_rel_p'])} | "
            f"{fmt_pct(s['mean_hp_r'])} | {s['mean_hp_f1']*100:.1f} | {s['min_hp_pred']} |"
        )
    lines.extend([
        "",
        "## Per-set INT8 Best-F1 and high-precision Relaxed Precision (logit space)",
        "",
        "| Eval set | v2 F1 | v3 F1 | soup F1 | v2 HP RelP (pred) | v3 HP RelP (pred) | soup HP RelP (pred) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for ename in PRIMARY_12 + ["en", "pt", "nl"]:
        f2 = results["v2"]["test_f1"][ename]["exact_f1"] * 100
        f3 = results["v3"]["test_f1"][ename]["exact_f1"] * 100
        fs = results["soup"]["test_f1"][ename]["exact_f1"] * 100
        h2 = results["v2"]["test_hp"][ename]
        h3 = results["v3"]["test_hp"][ename]
        hs = results["soup"]["test_hp"][ename]
        lines.append(
            f"| `{ename}` | {f2:.1f} | {f3:.1f} | {fs:.1f} | "
            f"{fmt_pct(h2['rel_p'])} ({h2['pred']} of {h2['gold']}) | "
            f"{fmt_pct(h3['rel_p'])} ({h3['pred']} of {h3['gold']}) | "
            f"{fmt_pct(hs['rel_p'])} ({hs['pred']} of {hs['gold']}) |"
        )
    lines.extend([
        "",
        f"## Winner (`{winner['name']}`) calibrated HP thresholds (logit and probability)",
        "",
        "| Eval set | Tok logit | Pair logit | Tok prob | Pair prob | Test HP ExP | Test HP RelP | Test HP ExR |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for ename in PRIMARY_12:
        c = winner["per_lang_cal"][ename]
        h = winner["test_hp"][ename]
        lines.append(
            f"| `{ename}` | {c['hp_logits'][0]:.2f} | {c['hp_logits'][1]:.2f} | {c['hp'][0]:.5f} | {c['hp'][1]:.5f} | "
            f"{fmt_pct(h['exact_p'])} | {fmt_pct(h['rel_p'])} | {fmt_pct(h['exact_r'])} |"
        )
    lines.append("")
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
