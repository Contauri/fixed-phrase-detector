"""Export Student v2 to INT8 LiteRT (.tflite) at SEQ_LEN=80 and calibrate directly on INT8."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

import litert_torch
from litert_quantizer import recipe
from litert_quantizer.quantizer import Quantizer
from ai_edge_litert.interpreter import Interpreter

from model import PrunedMmBertMwe, decode_fixed_phrases
from train_v2 import (
    APP_LANGUAGES,
    EXTRA_TEACHER_EVALS,
    PARSEME_LANGS,
    THRESH_GRID,
    encode_words,
)

MWE_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = MWE_ROOT / "data"
EVAL_DIR = DATA_DIR / "eval"
EVAL_PRELABEL_DIR = DATA_DIR / "eval-prelabelled"
CKPT_DIR = MWE_ROOT / "checkpoints" / "v2"
V1_TFLITE_PATH = MWE_ROOT / "checkpoints" / "v1" / "mwe_student_v1_int8.tflite"
V1_THRESH_PATH = MWE_ROOT / "checkpoints" / "v1" / "thresholds-v1.json"
REPORT_PATH = MWE_ROOT / "reports" / "step4-student-v2-report.md"
FP32_TFLITE_PATH = CKPT_DIR / "mwe_student_v2_fp32.tflite"
INT8_TFLITE_PATH = CKPT_DIR / "mwe_student_v2_int8.tflite"
INT8_THRESH_PATH = CKPT_DIR / "thresholds-v2-int8.json"
INT8_RESULTS_PATH = CKPT_DIR / "results-v2-int8.json"

SEQ_LEN = 80
MAX_WORDS = 48

# Reference Student v1 INT8 scores from Step 3 (SEQ_LEN=128, MAX_WORDS=48, FP32 thresholds,
# single-linkage decoder) used as fallback if v1 .tflite is not re-scored.
V1_INT8_BASELINE = {
    "sv": {"f1": 64.4, "hp_rel_p": 97.1},
    "uk": {"f1": 81.8, "hp_rel_p": 95.7},
    "fr": {"f1": 59.5, "hp_rel_p": 95.5},
    "pl": {"f1": 74.1, "hp_rel_p": 95.1},
    "en_teacher": {"f1": 65.8, "hp_rel_p": 94.1},
    "pt_teacher": {"f1": 60.9, "hp_rel_p": 94.1},
    "ru": {"f1": 66.7, "hp_rel_p": 92.9},
    "it": {"f1": 67.4, "hp_rel_p": 92.3},
    "es": {"f1": 55.1, "hp_rel_p": 91.7},
    "de": {"f1": 73.5, "hp_rel_p": 91.3},
    "ca": {"f1": 69.8, "hp_rel_p": 87.5},
    "nl": {"f1": 31.6, "hp_rel_p": 70.0},
    "pt": {"f1": 33.3, "hp_rel_p": 50.0},
    "en": {"f1": 36.1, "hp_rel_p": 48.5},
}


class FixedShapeWrapper(nn.Module):
    def __init__(self, model: PrunedMmBertMwe) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        word_pool: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model(input_ids, attention_mask, word_pool)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def make_fixed_inputs(tokenizer, sents: list[dict], pad_id: int) -> list[dict]:
    items = []
    for s in sents:
        words = [t["form"] for t in s["tokens"]]
        tids = [int(t["id"]) for t in s["tokens"]]
        input_ids, spans, kept_tids = encode_words(tokenizer, words, tids, max_seq_len=SEQ_LEN)
        if not spans or len(spans) > MAX_WORDS:
            continue
        ids_arr = np.full((1, SEQ_LEN), pad_id, dtype=np.int64)
        mask_arr = np.zeros((1, SEQ_LEN), dtype=np.int64)
        pool_arr = np.zeros((1, MAX_WORDS, SEQ_LEN), dtype=np.float32)
        ids_arr[0, : len(input_ids)] = input_ids
        mask_arr[0, : len(input_ids)] = 1
        for pos, (st, en) in enumerate(spans):
            pool_arr[0, pos, st:en] = 1.0 / max(1, en - st)

        kept_set = set(kept_tids)
        golds = []
        if "mwes" in s:
            for m in s["mwes"]:
                gt = tuple(sorted(int(x) for x in m["tokenIds"] if int(x) in kept_set))
                if len(gt) >= 2:
                    golds.append(gt)
        else:
            for p in s.get("phrases", []):
                if p.get("type") == "name":
                    continue
                pt = tuple(sorted(int(x) for x in p["tokens"] if int(x) in kept_set))
                if len(pt) >= 2:
                    golds.append(pt)
        items.append(
            {
                "input_ids": ids_arr,
                "attention_mask": mask_arr,
                "word_pool": pool_arr,
                "w_len": len(spans),
                "token_ids": kept_tids,
                "golds": golds,
            }
        )
    return items


def run_litert_logits(
    interp: Interpreter,
    in_details: list[dict],
    out_details: list[dict],
    items: list[dict],
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[float]]:
    logits: list[tuple[np.ndarray, np.ndarray]] = []
    times_ms: list[float] = []
    for it in items:
        for d in in_details:
            sh = tuple(d["shape"].tolist())
            if sh == (1, MAX_WORDS, SEQ_LEN):
                interp.set_tensor(d["index"], it["word_pool"].astype(d["dtype"]))
            elif "mask" in d["name"].lower():
                interp.set_tensor(d["index"], it["attention_mask"].astype(d["dtype"]))
            else:
                interp.set_tensor(d["index"], it["input_ids"].astype(d["dtype"]))
        t0 = time.perf_counter()
        interp.invoke()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        out_tensors = [interp.get_tensor(d["index"]) for d in out_details]
        lt_tok = next(t for t in out_tensors if t.shape[-1] == 2)
        lt_pair = next(t for t in out_tensors if t.shape[-1] == MAX_WORDS)
        w = it["w_len"]
        logits.append((lt_tok[0, :w, 0].copy(), lt_pair[0, :w, :w].copy()))
    return logits, times_ms


@torch.no_grad()
def run_fp32_logits(wrapper: FixedShapeWrapper, items: list[dict]) -> list[tuple[np.ndarray, np.ndarray]]:
    logits: list[tuple[np.ndarray, np.ndarray]] = []
    for it in items:
        tl, pl = wrapper(
            torch.from_numpy(it["input_ids"]),
            torch.from_numpy(it["attention_mask"]),
            torch.from_numpy(it["word_pool"]),
        )
        w = it["w_len"]
        logits.append((tl[0, :w, 0].numpy().copy(), pl[0, :w, :w].numpy().copy()))
    return logits


def fit_temperature(
    eval_items: dict[str, dict[str, list[dict]]],
    val_logits_by_name: dict[str, list[tuple[np.ndarray, np.ndarray]]],
) -> tuple[float, float]:
    tok_l_all: list[float] = []
    tok_y_all: list[float] = []
    pair_l_all: list[float] = []
    pair_y_all: list[float] = []

    for name, d in eval_items.items():
        if name in EXTRA_TEACHER_EVALS:
            continue
        for it, (tl, pl) in zip(d["val"], val_logits_by_name[name]):
            tid_to_pos = {tid: pos for pos, tid in enumerate(it["token_ids"])}
            w = it["w_len"]
            ty = np.zeros(w, dtype=np.float32)
            py = np.zeros((w, w), dtype=np.float32)
            for g in it["golds"]:
                idxs = [tid_to_pos[t] for t in g if t in tid_to_pos]
                for i in idxs:
                    ty[i] = 1.0
                for a in range(len(idxs)):
                    for c in range(a + 1, len(idxs)):
                        py[idxs[a], idxs[c]] = 1.0
            tok_l_all.extend(tl.tolist())
            tok_y_all.extend(ty.tolist())
            for i in range(w):
                for j in range(i + 1, w):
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


def score_items(
    items: list[dict],
    logits_list: list[tuple[np.ndarray, np.ndarray]],
    t_tok: float,
    t_pair: float,
    tok_thresh: float,
    pair_thresh: float,
) -> dict:
    gt = 0
    pt = 0
    ex = 0
    rel = 0
    for it, (tl, pl) in zip(items, logits_list):
        golds = it["golds"]
        gt += len(golds)
        tp = sigmoid(tl / t_tok).tolist()
        pp = sigmoid(pl / t_pair).tolist()
        preds = decode_fixed_phrases(tp, pp, it["token_ids"], tok_thresh, pair_thresh)
        pt += len(preds)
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
    p_ex = ex / pt if pt else 0.0
    r_ex = ex / gt if gt else 0.0
    f1_ex = (2 * p_ex * r_ex / (p_ex + r_ex)) if (p_ex + r_ex) else 0.0
    p_rel = rel / pt if pt else 0.0
    return {
        "pred": pt,
        "gold": gt,
        "exact_tp": ex,
        "exact_p": p_ex,
        "exact_r": r_ex,
        "exact_f1": f1_ex,
        "rel_p": p_rel,
        "tok_thresh": tok_thresh,
        "pair_thresh": pair_thresh,
    }


def calibrate_thresholds(
    val_items: list[dict],
    val_logits: list[tuple[np.ndarray, np.ndarray]],
    t_tok: float,
    t_pair: float,
) -> tuple[tuple[float, float], tuple[float, float]]:
    # Precompute probabilities once for fast grid search.
    probs = [(sigmoid(tl / t_tok).tolist(), sigmoid(pl / t_pair).tolist()) for tl, pl in val_logits]
    best_f1 = (-1.0, (0.55, 0.55))
    best_hp95_5 = (-1.0, None)
    best_hp95_3 = (-1.0, None)
    best_hp_any = (-1.0, -1.0, (0.92, 0.92))

    for tt in THRESH_GRID:
        for pt in THRESH_GRID:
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
            if f1 > best_f1[0]:
                best_f1 = (f1, (tt, pt))
            if pred_n >= 5 and p_rel >= 0.95 and r_ex > best_hp95_5[0]:
                best_hp95_5 = (r_ex, (tt, pt))
            if pred_n >= 3 and p_rel >= 0.95 and r_ex > best_hp95_3[0]:
                best_hp95_3 = (r_ex, (tt, pt))
            if pred_n >= 3 and (p_rel, r_ex) > (best_hp_any[0], best_hp_any[1]):
                best_hp_any = (p_rel, r_ex, (tt, pt))

    hp = best_hp95_5[1] or best_hp95_3[1] or best_hp_any[2]
    return best_f1[1], hp


def fmt_pct(v: float) -> str:
    return f"{v * 100:.1f}%"


def main() -> None:
    ckpt = torch.load(CKPT_DIR / "best.pt", map_location="cpu")
    fp32_thresh = json.loads((CKPT_DIR / "thresholds-v2.json").read_text(encoding="utf-8"))
    t_tok_fp32 = float(fp32_thresh["t_tok"])
    t_pair_fp32 = float(fp32_thresh["t_pair"])

    tokenizer = AutoTokenizer.from_pretrained(ckpt["model_id"])
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    model = PrunedMmBertMwe(
        model_id=ckpt["model_id"],
        keep_ids=ckpt["keep_ids"],
        unk_orig_id=ckpt["unk_orig_id"],
        attn_impl="eager",
        dropout=0.0,
    ).cpu().eval()
    model.load_state_dict(ckpt["model_state"])
    wrapper = FixedShapeWrapper(model).eval()

    sample_inputs = (
        torch.full((1, SEQ_LEN), pad_id, dtype=torch.long),
        torch.ones((1, SEQ_LEN), dtype=torch.long),
        torch.zeros((1, MAX_WORDS, SEQ_LEN), dtype=torch.float32),
    )

    print(f"Converting Student v2 to LiteRT FP32 at SEQ_LEN={SEQ_LEN}, MAX_WORDS={MAX_WORDS}...", flush=True)
    t0 = time.perf_counter()
    edge_model = litert_torch.convert(wrapper, sample_inputs)
    edge_model.export(str(FP32_TFLITE_PATH))
    fp32_mb = FP32_TFLITE_PATH.stat().st_size / (1024 * 1024)
    print(f"Exported FP32 LiteRT: {fp32_mb:.2f} MB in {time.perf_counter() - t0:.1f}s", flush=True)

    t1 = time.perf_counter()
    qt = Quantizer(str(FP32_TFLITE_PATH), quantization_recipe=recipe.dynamic_wi8_afp32())
    qt.quantize(serialize_to_path=str(INT8_TFLITE_PATH))
    int8_mb = INT8_TFLITE_PATH.stat().st_size / (1024 * 1024)
    print(f"Quantized INT8 LiteRT: {INT8_TFLITE_PATH} ({int8_mb:.2f} MB) in {time.perf_counter() - t1:.1f}s", flush=True)

    # Load all 15 eval sets.
    targets = [(lang, lang in PARSEME_LANGS) for lang in APP_LANGUAGES]
    for extra in EXTRA_TEACHER_EVALS:
        if (EVAL_PRELABEL_DIR / f"{extra}.json").exists():
            targets.append((extra, False))

    eval_items: dict[str, dict[str, list[dict]]] = {}
    for name, is_parseme in targets:
        path = (EVAL_DIR / f"{name}.json") if is_parseme else (EVAL_PRELABEL_DIR / f"{name}.json")
        data = json.loads(path.read_text(encoding="utf-8"))
        eval_items[name] = {
            "val": make_fixed_inputs(tokenizer, data.get("val", []), pad_id),
            "test": make_fixed_inputs(tokenizer, data.get("test", []), pad_id),
        }

    # Run INT8 inference with 8 threads for calibration and full test evaluation.
    interp_8 = Interpreter(model_path=str(INT8_TFLITE_PATH), num_threads=8)
    interp_8.allocate_tensors()
    in_8 = interp_8.get_input_details()
    out_8 = interp_8.get_output_details()
    print("Inputs:", [(d["name"], d["shape"].tolist(), str(d["dtype"])) for d in in_8], flush=True)
    print("Outputs:", [(d["name"], d["shape"].tolist(), str(d["dtype"])) for d in out_8], flush=True)

    val_int8_logits: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    test_int8_logits: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    times_8t: list[float] = []
    for name in eval_items:
        vl, _ = run_litert_logits(interp_8, in_8, out_8, eval_items[name]["val"])
        tl, tm = run_litert_logits(interp_8, in_8, out_8, eval_items[name]["test"])
        val_int8_logits[name] = vl
        test_int8_logits[name] = tl
        times_8t.extend(tm)

    # Measure single-thread latency on 200 sentences (uk + nl test splits).
    interp_1 = Interpreter(model_path=str(INT8_TFLITE_PATH), num_threads=1)
    interp_1.allocate_tensors()
    in_1 = interp_1.get_input_details()
    out_1 = interp_1.get_output_details()
    bench_items = (eval_items["uk"]["test"] + eval_items["nl"]["test"])[:200]
    # Warm up 5 runs.
    run_litert_logits(interp_1, in_1, out_1, bench_items[:5])
    _, times_1t = run_litert_logits(interp_1, in_1, out_1, bench_items)

    times_8t.sort()
    times_1t.sort()
    p50_8t = times_8t[int(len(times_8t) * 0.50)]
    p95_8t = times_8t[min(len(times_8t) - 1, int(len(times_8t) * 0.95))]
    p50_1t = times_1t[int(len(times_1t) * 0.50)]
    p95_1t = times_1t[min(len(times_1t) - 1, int(len(times_1t) * 0.95))]
    print(
        f"INT8 latency [1, {SEQ_LEN}]: 8-thread p50={p50_8t:.1f}ms p95={p95_8t:.1f}ms | "
        f"1-thread p50={p50_1t:.1f}ms p95={p95_1t:.1f}ms",
        flush=True,
    )

    # Direct INT8 temperature scaling + per-language threshold calibration on frozen val splits.
    t_tok_i8, t_pair_i8 = fit_temperature(eval_items, val_int8_logits)
    print(f"INT8 fitted temperatures: T_tok={t_tok_i8:.2f}, T_pair={t_pair_i8:.2f}", flush=True)

    int8_cals: dict[str, dict] = {}
    fp32_f1_res: dict[str, dict] = {}
    fp32_hp_res: dict[str, dict] = {}
    int8_f1_res: dict[str, dict] = {}
    int8_hp_res: dict[str, dict] = {}

    for name in eval_items:
        # Calibrate directly on INT8 val logits.
        f1_th_i8, hp_th_i8 = calibrate_thresholds(
            eval_items[name]["val"], val_int8_logits[name], t_tok_i8, t_pair_i8
        )
        int8_cals[name] = {"f1": list(f1_th_i8), "hp": list(hp_th_i8)}
        int8_f1_res[name] = score_items(
            eval_items[name]["test"], test_int8_logits[name], t_tok_i8, t_pair_i8, f1_th_i8[0], f1_th_i8[1]
        )
        int8_hp_res[name] = score_items(
            eval_items[name]["test"], test_int8_logits[name], t_tok_i8, t_pair_i8, hp_th_i8[0], hp_th_i8[1]
        )

        # Apples-to-apples FP32 evaluation at SEQ_LEN=80, MAX_WORDS=48 with FP32 thresholds.
        fp_logits = run_fp32_logits(wrapper, eval_items[name]["test"])
        f1_th_fp = fp32_thresh["per_lang"][name]["f1"]
        hp_th_fp = fp32_thresh["per_lang"][name]["hp"]
        fp32_f1_res[name] = score_items(
            eval_items[name]["test"], fp_logits, t_tok_fp32, t_pair_fp32, f1_th_fp[0], f1_th_fp[1]
        )
        fp32_hp_res[name] = score_items(
            eval_items[name]["test"], fp_logits, t_tok_fp32, t_pair_fp32, hp_th_fp[0], hp_th_fp[1]
        )
        print(
            f"  [{name:10s}] FP32 F1={fp32_f1_res[name]['exact_f1']*100:4.1f} HP_RelP={fp32_hp_res[name]['rel_p']*100:5.1f}% | "
            f"INT8 F1={int8_f1_res[name]['exact_f1']*100:4.1f} HP_RelP={int8_hp_res[name]['rel_p']*100:5.1f}% "
            f"(pred {int8_hp_res[name]['pred']}/{int8_hp_res[name]['gold']})",
            flush=True,
        )

    INT8_THRESH_PATH.write_text(
        json.dumps({"seq_len": SEQ_LEN, "max_words": MAX_WORDS, "t_tok": t_tok_i8, "t_pair": t_pair_i8, "per_lang": int8_cals}, indent=2),
        encoding="utf-8",
    )
    summary = {
        "seq_len": SEQ_LEN,
        "max_words": MAX_WORDS,
        "fp32_mb": fp32_mb,
        "int8_mb": int8_mb,
        "latency_8t_ms": {"p50": p50_8t, "p95": p95_8t, "n": len(times_8t)},
        "latency_1t_ms": {"p50": p50_1t, "p95": p95_1t, "n": len(times_1t)},
        "t_tok_int8": t_tok_i8,
        "t_pair_int8": t_pair_i8,
        "fp32_test_f1": fp32_f1_res,
        "fp32_test_hp": fp32_hp_res,
        "int8_test_f1": int8_f1_res,
        "int8_test_hp": int8_hp_res,
    }
    INT8_RESULTS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Append full INT8 vs FP32 vs Student v1 INT8 comparison to step4-student-v2-report.md.
    lines = [
        "",
        "## Real INT8 LiteRT export and direct INT8 calibration (`SEQ_LEN=80`)",
        "",
        f"- Exported INT8 file: `ml/mwe/checkpoints/v2/mwe_student_v2_int8.tflite` ({int8_mb:.2f} MB; FP32 LiteRT {fp32_mb:.2f} MB)",
        f"- Fixed input shape: `[1, {SEQ_LEN}]`, `MAX_WORDS={MAX_WORDS}`",
        f"- CPU latency (8 threads, {len(times_8t)} test sentences): p50 {p50_8t:.1f} ms, p95 {p95_8t:.1f} ms",
        f"- CPU latency (1 thread, {len(times_1t)} test sentences): p50 {p50_1t:.1f} ms, p95 {p95_1t:.1f} ms",
        f"- Direct INT8 temperatures: `T_tok={t_tok_i8:.2f}`, `T_pair={t_pair_i8:.2f}`",
        "",
        "| Eval set | Kind | v1 INT8 F1 | v2 FP32 F1 | v2 INT8 F1 | v1 INT8 HP RelP | v2 FP32 HP RelP | v2 INT8 HP RelP | v2 INT8 HP pred of gold |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    ordered = sorted(
        eval_items.keys(),
        key=lambda n: int8_hp_res[n]["rel_p"],
        reverse=True,
    )
    for name in ordered:
        kind = "PARSEME gold" if name in PARSEME_LANGS else "Teacher consensus"
        v1 = V1_INT8_BASELINE.get(name)
        v1_f1 = f"{v1['f1']:.1f}" if v1 else "n/a"
        v1_hp = f"{v1['hp_rel_p']:.1f}%" if v1 else "n/a"
        lines.append(
            f"| `{name}` | {kind} | {v1_f1} | {fp32_f1_res[name]['exact_f1']*100:.1f} | "
            f"{int8_f1_res[name]['exact_f1']*100:.1f} | {v1_hp} | "
            f"{fmt_pct(fp32_hp_res[name]['rel_p'])} | {fmt_pct(int8_hp_res[name]['rel_p'])} | "
            f"{int8_hp_res[name]['pred']} of {int8_hp_res[name]['gold']} |"
        )
    lines.append("")
    lines.append("## Direct INT8 calibrated thresholds (`thresholds-v2-int8.json`)")
    lines.append("")
    lines.append("| Eval set | F1 thresholds (tok, pair) | HP thresholds (tok, pair) |")
    lines.append("| --- | --- | --- |")
    for name in ordered:
        f_th = int8_cals[name]["f1"]
        h_th = int8_cals[name]["hp"]
        lines.append(f"| `{name}` | ({f_th[0]:.3f}, {f_th[1]:.3f}) | ({h_th[0]:.3f}, {h_th[1]:.3f}) |")
    lines.append("")

    if REPORT_PATH.exists():
        REPORT_PATH.write_text(REPORT_PATH.read_text(encoding="utf-8") + "\n".join(lines), encoding="utf-8")
    else:
        REPORT_PATH.write_text("# Step 4 Student v2 report\n" + "\n".join(lines), encoding="utf-8")
    print(f"Updated {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
