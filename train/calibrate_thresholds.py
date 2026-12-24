#!/usr/bin/env python3
"""Sweep per-language s1_th, ov_th, and use_ov on modular UnifiedMweV4 LiteRT packs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "train"))
sys.path.insert(0, str(REPO_ROOT / "tool"))
from emb4_binary import Emb4Reader  # noqa: E402
from mbpe_tokenizer import StandaloneMbpeTokenizer  # noqa: E402
from stage1_binary import Mwe1Reader  # noqa: E402
from stage1_matcher import BinaryStage1Matcher  # noqa: E402

vrp = __import__("verify-release-pack")

DEFAULT_S1_GRID = (-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
DEFAULT_OV_GRID = (2.5, 3.0, 3.5)
GOLD_EVALS = (
    ("en_teacher", "en"),
    ("es", "es"),
    ("ca", "ca"),
    ("fr", "fr"),
    ("de", "de"),
    ("it", "it"),
    ("pt_teacher", "pt"),
    ("nl_teacher", "nl"),
    ("pl", "pl"),
    ("sv", "sv"),
    ("ru", "ru"),
    ("uk", "uk"),
)


def prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2.0 * p * r / (p + r) if (p + r) else 0.0
    return {"p": round(p, 4), "r": round(r, 4), "f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn}


def load_eval_rows(eval_dir: Path, eval_name: str) -> list[dict]:
    pre = eval_dir.parent / "eval-prelabelled" / f"{eval_name}.json"
    path = pre if pre.is_file() else (eval_dir / f"{eval_name}.json")
    if not path.is_file():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    return list(raw.get("val", [])) + list(raw.get("test", []))


def main() -> int:
    import numpy as np
    from ai_edge_litert.interpreter import Interpreter

    parser = argparse.ArgumentParser(description="Calibrate per-language thresholds for modular UnifiedMweV4 packs")
    parser.add_argument("--base-dir", required=True, type=Path)
    parser.add_argument("--langs-dir", required=True, type=Path)
    parser.add_argument("--eval-dir", required=True, type=Path)
    parser.add_argument("--out-thresholds", type=Path)
    parser.add_argument("--min-precision", type=float, default=0.70)
    parser.add_argument("--min-s1-th", type=float, default=-1.0)
    args = parser.parse_args()

    base_cfg = json.loads((args.base_dir / "base_config.json").read_text(encoding="utf-8"))
    tau = float(base_cfg["early_exit_tau"])
    ov_max = float(base_cfg["early_exit_ov_max"])

    core_emb = Emb4Reader(args.base_dir / "emb_core.bin")
    tok = StandaloneMbpeTokenizer(args.base_dir / "mwe_bpe.bin")
    lo = Interpreter(model_path=str(args.base_dir / "mwe_v4_L0_L4_noemb_int8.tflite"))
    hi = Interpreter(model_path=str(args.base_dir / "mwe_v4_L4_L12_int8.tflite"))
    lo.allocate_tensors()
    hi.allocate_tensors()
    lo_in, lo_out = vrp.map_inputs(lo), vrp.map_outputs(lo)
    hi_in, hi_out = vrp.map_inputs(hi), vrp.map_outputs(hi)

    selected: dict[str, dict] = {}
    print(f"{'eval':11s} {'s1_th':>5s} {'ov':>5s} {'P':>6s} {'R':>6s} {'F1':>6s} {'ee%':>6s}")

    for eval_name, lang in GOLD_EVALS:
        rows = load_eval_rows(args.eval_dir, eval_name)
        if not rows:
            print(f"{eval_name:11s} (missing {eval_name}.json)")
            continue
        emb_reader = Emb4Reader(args.langs_dir / lang / "emb.bin")
        matcher = BinaryStage1Matcher(lang, Mwe1Reader(args.langs_dir / lang / "stage1.bin").slice_for(lang))

        cached = []
        for r in rows:
            td = r["tokens"][: vrp.MAX_WORDS]
            ts = {int(t["id"]) for t in td}
            if "mwes" in r:
                golds = {tuple(sorted(int(x) for x in mw["tokenIds"] if int(x) in ts)) for mw in r["mwes"]}
            else:
                golds = {tuple(sorted(int(x) for x in ph["tokens"] if int(x) in ts)) for ph in r.get("phrases", []) if ph.get("type") != "name"}
            golds = {g for g in golds if len(g) >= 2}

            words = [str(t["form"]) for t in td]
            tids = [int(t["id"]) for t in td]
            is_punct = [bool(t.get("isPunct", False)) for t in td]
            input_ids, attn, spans, kept = tok.encode_words(words, tids)
            enc_row = {
                "words": words,
                "token_ids": tids,
                "is_punct": is_punct,
                "input_ids": input_ids,
                "attention_mask": attn,
                "word_spans": spans,
                "kept_token_ids": kept,
            }
            s1_hits = [h for h in matcher.match_tokens(td) if len(h["token_ids"]) >= 2]
            tens, vh, fp_hits = vrp.encode_tensors(enc_row, s1_hits)
            embeds = emb_reader.embed_sequence_with_fallback_np(tens[0][0].tolist(), core_emb)
            for idx, arr in zip(lo_in, [embeds] + tens[1:]):
                lo.set_tensor(idx, arr)
            lo.invoke()
            h4 = np.asarray(lo.get_tensor(lo_out["h4"])).copy()
            t4 = np.asarray(lo.get_tensor(lo_out["tok"])).copy()
            p4 = np.asarray(lo.get_tensor(lo_out["pair"])).copy()
            c4 = np.asarray(lo.get_tensor(lo_out["cand"])).copy()
            for idx, arr in zip(hi_in, [h4] + tens[1:]):
                hi.set_tensor(idx, arr)
            hi.invoke()
            t12 = np.asarray(hi.get_tensor(hi_out["tok"])).copy()
            p12 = np.asarray(hi.get_tensor(hi_out["pair"])).copy()
            c12 = np.asarray(hi.get_tensor(hi_out["cand"])).copy()
            cached.append((golds, kept, vh, fp_hits, t4, p4, c4, t12, p12, c12))

        best_any = None
        best_prec = None
        s1_grid = [th for th in DEFAULT_S1_GRID if th >= args.min_s1_th]
        for use_ov in (False, True):
            ov_opts = DEFAULT_OV_GRID if use_ov else (3.0,)
            for ov_th in ov_opts:
                for s1_th in s1_grid:
                    tp = fp = fn = exited = 0
                    for golds, kept, vh, fp_hits, t4, p4, c4, t12, p12, c12 in cached:
                        s1_w = set()
                        for h in vh:
                            s1_w.update(h["_wis"])
                        for h in fp_hits:
                            s1_w.update(h["_wis"])
                        non_s1 = [float(vrp.sigmoid(t4[0, wi, 0])) for wi in range(len(kept)) if wi not in s1_w]
                        do_exit = all(abs(float(c4[0, i])) >= tau for i in range(len(vh))) and (
                            (not use_ov) or ((max(non_s1) if non_s1 else 0.0) < ov_max)
                        )
                        if do_exit:
                            exited += 1
                            tu, pu, cu = t4, p4, c4
                        else:
                            tu, pu, cu = t12, p12, c12
                        preds, _ = vrp._decode_row_phrases(
                            fp_hits, vh, kept, tu, pu, cu,
                            {"s1_th": s1_th, "ov_th": ov_th, "use_ov": use_ov},
                        )
                        pred_set = {tuple(sp) for sp in preds}
                        tp += len(pred_set & golds)
                        fp += len(pred_set - golds)
                        fn += len(golds - pred_set)
                    m = prf(tp, fp, fn)
                    ee = exited / max(1, len(cached)) * 100.0
                    cand = (m["f1"], m["p"], s1_th, ov_th, use_ov, m, ee)
                    if best_any is None or cand[0] > best_any[0]:
                        best_any = cand
                    if m["p"] >= args.min_precision and (best_prec is None or cand[0] > best_prec[0]):
                        best_prec = cand

        chosen = best_prec if best_prec is not None else best_any
        _, _, s1_th, ov_th, use_ov, m, ee = chosen
        ov_lbl = f"{ov_th:.1f}" if use_ov else "off"
        print(f"{eval_name:11s} {s1_th:5.1f} {ov_lbl:>5s} {m['p']:6.3f} {m['r']:6.3f} {m['f1']*100:5.1f}% {ee:5.1f}%")
        selected[lang] = {"s1_th": float(s1_th), "ov_th": float(ov_th), "use_ov": bool(use_ov)}

    if args.out_thresholds is not None:
        out = {
            "schema_version": int(base_cfg["schema_version"]),
            "model_version": str(base_cfg["model_version"]),
            "seq_len": int(base_cfg["seq_len"]),
            "max_words": int(base_cfg["max_words"]),
            "max_cands": int(base_cfg["max_cands"]),
            "struct_feat_dim": int(base_cfg["struct_feat_dim"]),
            "hidden_size": int(base_cfg["hidden_size"]),
            "early_exit_tau": tau,
            "early_exit_ov_max": ov_max,
            "per_lang": selected,
        }
        args.out_thresholds.parent.mkdir(parents=True, exist_ok=True)
        args.out_thresholds.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {args.out_thresholds}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
