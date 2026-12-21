"""Export Student v4 checkpoints (stageA, stageB, soup) to fixed-shape [1, 80] INT8 LiteRT."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import litert_torch
import torch
from ai_edge_litert.interpreter import Interpreter
from litert_quantizer import recipe
from litert_quantizer.quantizer import Quantizer
from transformers import AutoTokenizer

import export_litert_v3 as ev3
from model import PrunedMmBertMwe
from train_v3 import APP_LANGUAGES, EXTRA_TEACHER_EVALS, PARSEME_LANGS

REPO_ROOT = Path(__file__).resolve().parent.parent


def export_one(tag: str, ckpt_dir: Path, eval_items: dict, tokenizer, pad_id: int, out_prefix: str = "mwe_student_v4") -> None:
    ckpt_path = ckpt_dir / f"best-{tag}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

    fp32_path = ckpt_dir / f"{out_prefix}_{tag}_fp32.tflite"
    int8_path = ckpt_dir / f"{out_prefix}_{tag}_int8.tflite"
    res_path = ckpt_dir / f"results-{out_prefix.replace('mwe_student_', '')}-{tag}-int8.json"

    ckpt = torch.load(ckpt_path, map_location="cpu")
    model = PrunedMmBertMwe(
        model_id=ckpt["model_id"],
        keep_ids=ckpt["keep_ids"],
        unk_orig_id=ckpt["unk_orig_id"],
        attn_impl="eager",
        dropout=0.0,
    ).cpu().eval()
    model.load_state_dict(ckpt["model_state"])
    wrapper = ev3.FixedShapeWrapper(model).eval()

    sample_inputs = (
        torch.full((1, ev3.SEQ_LEN), pad_id, dtype=torch.long),
        torch.ones((1, ev3.SEQ_LEN), dtype=torch.long),
        torch.zeros((1, ev3.MAX_WORDS, ev3.SEQ_LEN), dtype=torch.float32),
    )

    print(f"[{tag}] Converting to LiteRT FP32 [{ev3.SEQ_LEN}, {ev3.MAX_WORDS}]...", flush=True)
    t0 = time.perf_counter()
    edge_model = litert_torch.convert(wrapper, sample_inputs)
    edge_model.export(str(fp32_path))
    fp32_mb = fp32_path.stat().st_size / (1024 * 1024)
    print(f"[{tag}] Exported FP32: {fp32_mb:.2f} MB in {time.perf_counter() - t0:.1f}s", flush=True)

    t1 = time.perf_counter()
    qt = Quantizer(str(fp32_path), quantization_recipe=recipe.dynamic_wi8_afp32())
    qt.quantize(serialize_to_path=str(int8_path))
    int8_mb = int8_path.stat().st_size / (1024 * 1024)
    print(f"[{tag}] Quantized INT8: {int8_path} ({int8_mb:.2f} MB) in {time.perf_counter() - t1:.1f}s", flush=True)

    interp_8 = Interpreter(model_path=str(int8_path), num_threads=8)
    interp_8.allocate_tensors()
    in_8 = interp_8.get_input_details()
    out_8 = interp_8.get_output_details()

    val_logits = {}
    test_logits = {}
    times_8t: list[float] = []
    for name in eval_items:
        vl, _ = ev3.run_litert_logits(interp_8, in_8, out_8, eval_items[name]["val"])
        tl, tm = ev3.run_litert_logits(interp_8, in_8, out_8, eval_items[name]["test"])
        val_logits[name] = vl
        test_logits[name] = tl
        times_8t.extend(tm)

    interp_1 = Interpreter(model_path=str(int8_path), num_threads=1)
    interp_1.allocate_tensors()
    in_1 = interp_1.get_input_details()
    out_1 = interp_1.get_output_details()
    bench = (eval_items["uk"]["test"] + eval_items["nl"]["test"])[:200]
    ev3.run_litert_logits(interp_1, in_1, out_1, bench[:5])
    _, times_1t = ev3.run_litert_logits(interp_1, in_1, out_1, bench)

    times_8t.sort()
    times_1t.sort()
    p50_8t = times_8t[int(len(times_8t) * 0.50)]
    p50_1t = times_1t[int(len(times_1t) * 0.50)]
    t_tok, t_pair = ev3.fit_temperature(eval_items, val_logits)

    f1_res = {}
    hp_res = {}
    cals = {}
    for name in eval_items:
        f1_th, hp_th = ev3.calibrate_thresholds(eval_items[name]["val"], val_logits[name], t_tok, t_pair)
        cals[name] = {"f1": list(f1_th), "hp": list(hp_th)}
        f1_res[name] = ev3.score_items(eval_items[name]["test"], test_logits[name], t_tok, t_pair, f1_th[0], f1_th[1])
        hp_res[name] = ev3.score_items(eval_items[name]["test"], test_logits[name], t_tok, t_pair, hp_th[0], hp_th[1])

    out = {
        "tag": tag,
        "fp32_mb": fp32_mb,
        "int8_mb": int8_mb,
        "p50_8t_ms": p50_8t,
        "p50_1t_ms": p50_1t,
        "t_tok": t_tok,
        "t_pair": t_pair,
        "thresholds": cals,
        "test_f1": f1_res,
        "test_hp": hp_res,
    }
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    macro_f1 = sum(f1_res[n]["exact_f1"] for n in eval_items if n not in {"en", "pt", "nl"}) / 12.0 * 100
    print(
        f"[{tag}] INT8 8t p50={p50_8t:.1f}ms | 1t p50={p50_1t:.1f}ms | "
        f"Macro Best-F1 (12 primary)={macro_f1:.1f} | wrote {res_path}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Student v4/v4.1 LiteRT INT8 models")
    parser.add_argument("--artifacts-dir", type=Path, default=REPO_ROOT)
    parser.add_argument("--ckpt-dir", type=Path, default=None)
    parser.add_argument("--out-prefix", default="mwe_student_v4")
    parser.add_argument("--tag", default="soup")
    parser.add_argument("--tags", default="", help="Comma-separated list of tags (overrides --tag)")
    parser.add_argument("--all", action="store_true", help="Export stageA, stageB, and soup")
    args = parser.parse_args()

    data_dir = args.artifacts_dir / "data"
    ckpt_dir = args.ckpt_dir or (args.artifacts_dir / "checkpoints" / "v4")
    eval_dir = data_dir / "eval"
    eval_pre_dir = data_dir / "eval-prelabelled"

    tokenizer = AutoTokenizer.from_pretrained("jhu-clsp/mmBERT-small", local_files_only=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    targets = [(lang, lang in PARSEME_LANGS) for lang in APP_LANGUAGES]
    for extra in EXTRA_TEACHER_EVALS:
        if (eval_pre_dir / f"{extra}.json").exists():
            targets.append((extra, False))
    eval_items = {}
    for name, is_parseme in targets:
        path = (eval_dir / f"{name}.json") if is_parseme else (eval_pre_dir / f"{name}.json")
        data = json.loads(path.read_text(encoding="utf-8"))
        eval_items[name] = {
            "val": ev3.make_fixed_inputs(tokenizer, data.get("val", []), pad_id),
            "test": ev3.make_fixed_inputs(tokenizer, data.get("test", []), pad_id),
        }

    if args.tags:
        tags = [t.strip() for t in args.tags.split(",") if t.strip()]
    elif args.all:
        tags = ["stageA", "stageB", "soup"]
    else:
        tags = [args.tag]
    for tag in tags:
        export_one(tag, ckpt_dir, eval_items, tokenizer, pad_id, out_prefix=args.out_prefix)


if __name__ == "__main__":
    main()
