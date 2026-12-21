"""Export Student v1 to dynamic-range INT8 LiteRT (.tflite) and verify parity and latency."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoTokenizer

import litert_torch
from litert_quantizer import recipe
from litert_quantizer.quantizer import Quantizer
from ai_edge_litert.interpreter import Interpreter

from model import PrunedMmBertMwe, decode_fixed_phrases
from train_v1 import encode_words

MWE_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = MWE_ROOT / "data"
CKPT_DIR = MWE_ROOT / "checkpoints" / "v1"
REPORT_PATH = MWE_ROOT / "reports" / "step3-student-v1-report.md"
TFLITE_PATH = CKPT_DIR / "mwe_student_v1_int8.tflite"

SEQ_LEN = 128
MAX_WORDS = 48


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


def score_items(preds_list: list[list[tuple[int, ...]]], golds_list: list[list[tuple[int, ...]]]) -> dict:
    gt = sum(len(g) for g in golds_list)
    pt = sum(len(p) for p in preds_list)
    ex = 0
    rel = 0
    for preds, golds in zip(preds_list, golds_list):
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
    return {"pred": pt, "gold": gt, "ex_p": p_ex, "ex_r": r_ex, "ex_f1": f1_ex, "rel_p": p_rel}


def main() -> None:
    ckpt = torch.load(CKPT_DIR / "best.pt", map_location="cpu")
    thresh = json.loads((CKPT_DIR / "thresholds-v1.json").read_text(encoding="utf-8"))
    t_tok = float(thresh["t_tok"])
    t_pair = float(thresh["t_pair"])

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

    print("Converting to LiteRT FP32 then quantizing to dynamic-range INT8...")
    t0 = time.perf_counter()
    fp32_path = CKPT_DIR / "mwe_student_v1_fp32.tflite"
    edge_model = litert_torch.convert(wrapper, sample_inputs)
    edge_model.export(str(fp32_path))
    fp32_size_mb = fp32_path.stat().st_size / (1024 * 1024)
    print(f"Exported FP32 LiteRT: {fp32_size_mb:.2f} MB in {time.perf_counter() - t0:.1f}s")

    t1 = time.perf_counter()
    qt = Quantizer(str(fp32_path), quantization_recipe=recipe.dynamic_wi8_afp32())
    qt.quantize(serialize_to_path=str(TFLITE_PATH))
    size_mb = TFLITE_PATH.stat().st_size / (1024 * 1024)
    print(f"Quantized INT8 LiteRT: {TFLITE_PATH} ({size_mb:.2f} MB) in {time.perf_counter() - t1:.1f}s")

    # Verify parity and latency with ai_edge_litert Interpreter.
    interp = Interpreter(model_path=str(TFLITE_PATH))
    interp.allocate_tensors()
    in_details = interp.get_input_details()
    out_details = interp.get_output_details()
    print("Inputs:", [(d["name"], d["shape"].tolist(), str(d["dtype"])) for d in in_details])
    print("Outputs:", [(d["name"], d["shape"].tolist(), str(d["dtype"])) for d in out_details])

    parity_rows = []
    all_times_ms: list[float] = []
    for lang, eval_path in [
        ("nl", DATA_DIR / "eval" / "nl.json"),
        ("uk", DATA_DIR / "eval-prelabelled" / "uk.json"),
    ]:
        data = json.loads(eval_path.read_text(encoding="utf-8"))
        items = make_fixed_inputs(tokenizer, data["test"], pad_id)
        tt, pt = thresh["per_lang"][lang]["f1"]
        fp_preds = []
        lt_preds = []
        golds = [it["golds"] for it in items]

        with torch.no_grad():
            for it in items:
                tl, pl = wrapper(
                    torch.from_numpy(it["input_ids"]),
                    torch.from_numpy(it["attention_mask"]),
                    torch.from_numpy(it["word_pool"]),
                )
                w = it["w_len"]
                fp_tp = sigmoid(tl[0, :w, 0].numpy() / t_tok).tolist()
                fp_pp = sigmoid(pl[0, :w, :w].numpy() / t_pair).tolist()
                fp_preds.append(decode_fixed_phrases(fp_tp, fp_pp, it["token_ids"], tt, pt))

                # Match inputs by shape so tensor order cannot silently mismatch.
                for d in in_details:
                    sh = tuple(d["shape"].tolist())
                    if sh == (1, MAX_WORDS, SEQ_LEN):
                        interp.set_tensor(d["index"], it["word_pool"].astype(d["dtype"]))
                    elif "mask" in d["name"].lower():
                        interp.set_tensor(d["index"], it["attention_mask"].astype(d["dtype"]))
                    else:
                        interp.set_tensor(d["index"], it["input_ids"].astype(d["dtype"]))

                ti = time.perf_counter()
                interp.invoke()
                elapsed = (time.perf_counter() - ti) * 1000.0
                all_times_ms.append(elapsed)

                out_tensors = [interp.get_tensor(d["index"]) for d in out_details]
                lt_tok = next(t for t in out_tensors if t.shape[-1] == 2)
                lt_pair = next(t for t in out_tensors if t.shape[-1] == MAX_WORDS)
                lt_tp = sigmoid(lt_tok[0, :w, 0] / t_tok).tolist()
                lt_pp = sigmoid(lt_pair[0, :w, :w] / t_pair).tolist()
                lt_preds.append(decode_fixed_phrases(lt_tp, lt_pp, it["token_ids"], tt, pt))

        fp_sc = score_items(fp_preds, golds)
        lt_sc = score_items(lt_preds, golds)
        parity_rows.append((lang, len(items), fp_sc, lt_sc))
        print(
            f"  [{lang}] FP32 ExF1={fp_sc['ex_f1'] * 100:.1f} (ExP={fp_sc['ex_p'] * 100:.1f}%) | "
            f"INT8 ExF1={lt_sc['ex_f1'] * 100:.1f} (ExP={lt_sc['ex_p'] * 100:.1f}%)"
        )

    all_times_ms.sort()
    p50 = all_times_ms[int(len(all_times_ms) * 0.50)]
    p95 = all_times_ms[min(len(all_times_ms) - 1, int(len(all_times_ms) * 0.95))]
    print(f"INT8 LiteRT CPU latency: p50={p50:.1f} ms, p95={p95:.1f} ms")

    section = [
        "",
        "## Real INT8 LiteRT export and parity",
        "",
        f"- Exported file: `ml/mwe/checkpoints/v1/mwe_student_v1_int8.tflite` ({size_mb:.2f} MB; FP32 LiteRT {fp32_size_mb:.2f} MB)",
        f"- CPU latency ({len(all_times_ms)} test sentences, fixed shape `[1, 128]`): p50 {p50:.1f} ms, p95 {p95:.1f} ms",
        "",
        "| Lang | Sentences | FP32 ExF1 | INT8 ExF1 | FP32 ExP | INT8 ExP | FP32 RelP | INT8 RelP |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for lang, n, fp, lt in parity_rows:
        section.append(
            f"| `{lang}` | {n} | {fp['ex_f1'] * 100:.1f} | {lt['ex_f1'] * 100:.1f} | "
            f"{fp['ex_p'] * 100:.1f}% | {lt['ex_p'] * 100:.1f}% | {fp['rel_p'] * 100:.1f}% | {lt['rel_p'] * 100:.1f}% |"
        )
    section.append("")
    if REPORT_PATH.exists():
        REPORT_PATH.write_text(REPORT_PATH.read_text(encoding="utf-8") + "\n".join(section), encoding="utf-8")
        print(f"Appended LiteRT section to {REPORT_PATH}")


if __name__ == "__main__":
    main()
