#!/usr/bin/env python3
"""Package a modular v5+ release (mwe_base with emb_core + MBPE v2, 12 delta language packs, parity_fixture.json, metrics.json, SHA256SUMS.txt)."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "train"))
sys.path.insert(0, str(REPO_ROOT / "tool"))
from emb4_binary import Emb4Reader  # noqa: E402
from stage1_binary import Mwe1Reader  # noqa: E402
from stage1_matcher import BinaryStage1Matcher  # noqa: E402

verify_mod = __import__("verify-release-pack")
ALL_12 = verify_mod.ALL_12


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def add_regular_file(tf: tarfile.TarFile, src: Path, arcname: str) -> None:
    info = tf.gettarinfo(str(src), arcname=arcname)
    info.mode = 0o644
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    with src.open("rb") as fh:
        tf.addfile(info, fh)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default="v5")
    parser.add_argument("--modular-dir", required=True, type=Path)
    parser.add_argument("--source-fixture", required=True, type=Path)
    parser.add_argument("--thresholds", type=Path, default=REPO_ROOT / "config" / "thresholds.json")
    parser.add_argument("--eval-report", type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()

    base_dir = args.modular_dir / "base"
    langs_dir = args.modular_dir / "lang"
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    lo_path = base_dir / "mwe_v4_L0_L4_noemb_int8.tflite"
    core_emb_path = base_dir / "emb_core.bin"
    compat_id = verify_mod.compute_compat_id(lo_path, core_emb_path)
    core_emb = Emb4Reader(core_emb_path)

    master_thresh = json.loads(args.thresholds.read_text(encoding="utf-8"))
    base_cfg = {
        "schema_version": int(master_thresh["schema_version"]),
        "model_version": args.version,
        "compat_id": compat_id,
        "seq_len": int(master_thresh["seq_len"]),
        "max_words": int(master_thresh["max_words"]),
        "max_cands": int(master_thresh["max_cands"]),
        "struct_feat_dim": int(master_thresh["struct_feat_dim"]),
        "hidden_size": int(master_thresh["hidden_size"]),
        "early_exit_tau": float(master_thresh["early_exit_tau"]),
        "early_exit_ov_max": float(master_thresh["early_exit_ov_max"]),
        "languages": list(ALL_12),
    }
    (base_dir / "base_config.json").write_text(json.dumps(base_cfg, indent=2) + "\n", encoding="utf-8")

    emb_readers: dict[str, Emb4Reader] = {}
    matchers: dict[str, BinaryStage1Matcher] = {}
    for lang in ALL_12:
        ldir = langs_dir / lang
        lc = master_thresh["per_lang"][lang]
        l_thresh = {
            "schema_version": int(master_thresh["schema_version"]),
            "lang": lang,
            "compat_id": compat_id,
            "s1_th": float(lc["s1_th"]),
            "ov_th": float(lc["ov_th"]),
            "use_ov": bool(lc["use_ov"]),
        }
        (ldir / "thresholds.json").write_text(json.dumps(l_thresh, indent=2) + "\n", encoding="utf-8")
        emb_readers[lang] = Emb4Reader(ldir / "emb.bin")
        matchers[lang] = BinaryStage1Matcher(lang, Mwe1Reader(ldir / "stage1.bin").slice_for(lang))

    lo = Interpreter(model_path=str(lo_path))
    hi = Interpreter(model_path=str(base_dir / "mwe_v4_L4_L12_int8.tflite"))
    lo.allocate_tensors()
    hi.allocate_tensors()
    lo_in, lo_out = verify_mod.map_inputs(lo), verify_mod.map_outputs(lo)
    hi_in, hi_out = verify_mod.map_inputs(hi), verify_mod.map_outputs(hi)

    tau = float(base_cfg["early_exit_tau"])
    ov_max = float(base_cfg["early_exit_ov_max"])
    src_rows = json.loads(args.source_fixture.read_text(encoding="utf-8"))
    fixture_rows: list[dict] = []
    for row in src_rows:
        lang = row["lang"]
        cfg = master_thresh["per_lang"][lang]
        emb_reader = emb_readers[lang]
        toks = [
            {"id": int(tid), "form": str(w), "isPunct": bool(p)}
            for tid, w, p in zip(row["token_ids"], row["words"], row["is_punct"])
        ][: verify_mod.MAX_WORDS]
        s1_hits = [h for h in matchers[lang].match_tokens(toks) if len(h["token_ids"]) >= 2]
        tens, vh = verify_mod.encode_tensors(row, s1_hits)
        has_active = any(not h["is_blocked"] for h in vh)
        if not has_active and not cfg["use_ov"]:
            phrases: list[list[int]] = []
        else:
            embeds = emb_reader.embed_sequence_with_fallback_np(tens[0][0].tolist(), core_emb)
            for idx, arr in zip(lo_in, [embeds] + tens[1:]):
                lo.set_tensor(idx, arr)
            lo.invoke()
            h4 = np.asarray(lo.get_tensor(lo_out["h4"]))
            t4 = np.asarray(lo.get_tensor(lo_out["tok"]))
            p4 = np.asarray(lo.get_tensor(lo_out["pair"]))
            c4 = np.asarray(lo.get_tensor(lo_out["cand"]))
            s1_w = set()
            for h in vh:
                s1_w.update(h["_wis"])
            kept = [int(x) for x in row["kept_token_ids"]]
            non_s1 = [float(verify_mod.sigmoid(t4[0, wi, 0])) for wi in range(len(kept)) if wi not in s1_w]
            do_exit = all(abs(float(c4[0, i])) >= tau for i in range(len(vh))) and (
                (not cfg["use_ov"]) or ((max(non_s1) if non_s1 else 0.0) < ov_max)
            )
            if do_exit:
                tok_use, pair_use, cand_use = t4, p4, c4
            else:
                for idx, arr in zip(hi_in, [h4] + tens[1:]):
                    hi.set_tensor(idx, arr)
                hi.invoke()
                tok_use = np.asarray(hi.get_tensor(hi_out["tok"]))
                pair_use = np.asarray(hi.get_tensor(hi_out["pair"]))
                cand_use = np.asarray(hi.get_tensor(hi_out["cand"]))
            pool = []
            s1_keys = set()
            for i, h in enumerate(vh):
                if h["is_blocked"]:
                    continue
                s1_keys.add(tuple(h["token_ids"]))
                sc = 100.0 if h["is_fast_path"] else float(cand_use[0, i])
                if h["is_fast_path"] or sc >= float(cfg["s1_th"]):
                    pool.append({"token_ids": h["token_ids"], "score": sc})
            if cfg["use_ov"]:
                n = len(kept)
                tp = verify_mod.sigmoid(tok_use[0, :n, 0]).tolist()
                pp = verify_mod.sigmoid(pair_use[0, :n, :n]).tolist()
                for sp in verify_mod.decode_fixed_phrases(tp, pp, kept, 0.5, 0.5):
                    if tuple(sp) in s1_keys:
                        continue
                    wis = [kept.index(x) for x in sp if x in kept]
                    sc = float(np.mean([tok_use[0, w, 0] for w in wis])) if wis else 0.0
                    if sc >= float(cfg["ov_th"]):
                        pool.append({"token_ids": sp, "score": sc})
            phrases = sorted(sorted(c["token_ids"]) for c in verify_mod.dedup_by_score(pool))

        # Probe up to 2 core tokens, 2 delta tokens, and OOV (999999) for cross-runtime parity.
        core_probes = []
        delta_probes = []
        for tid in row["input_ids"]:
            itid = int(tid)
            if itid == 0:
                continue
            if emb_reader.row_for_token_or_none(itid) is not None:
                if itid not in delta_probes and len(delta_probes) < 2:
                    delta_probes.append(itid)
            elif itid not in core_probes and len(core_probes) < 2:
                core_probes.append(itid)
        probe_ids = core_probes + delta_probes + [999999]
        probe_vals = [
            [round(v, 7) for v in emb_reader.dequantize_token_with_fallback_list(pid, core_emb)[:8]]
            for pid in probe_ids
        ]

        fixture_rows.append(
            {
                **row,
                "stage1_spans": sorted(sorted(h["token_ids"]) for h in s1_hits),
                "phrases": phrases,
                "emb_probe_token_ids": probe_ids,
                "emb_probe_values": probe_vals,
            }
        )

    fixture_path = out_dir / "parity_fixture.json"
    fixture_path.write_text(json.dumps(fixture_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    base_archive_name = f"contauri-mwe-base-{args.version}.tar.gz"
    base_archive_path = out_dir / base_archive_name
    with tarfile.open(base_archive_path, "w:gz") as tf:
        for req in verify_mod.BASE_REQUIRED_FILES:
            add_regular_file(tf, base_dir / req, req)

    lang_archive_names: list[str] = []
    for lang in ALL_12:
        name = f"contauri-mwe-lang-{lang}-{args.version}.tar.gz"
        lang_archive_names.append(name)
        with tarfile.open(out_dir / name, "w:gz") as tf:
            for req in verify_mod.LANG_REQUIRED_FILES:
                add_regular_file(tf, langs_dir / lang / req, req)

    metrics_path = out_dir / "metrics.json"
    sys.argv = [
        "verify-release-pack.py",
        "--base-dir", str(base_dir),
        "--langs-dir", str(langs_dir),
        "--fixture", str(fixture_path),
        "--base-archive", str(base_archive_path),
        "--lang-archives-dir", str(out_dir),
        "--version", args.version,
        "--check-thresholds", str(args.thresholds),
        *(["--eval-report", str(args.eval_report)] if args.eval_report else []),
        "--strict-parity",
        "--max-mismatches", "0",
        "--write-metrics", str(metrics_path),
    ]
    rc = verify_mod.main()
    if rc != 0:
        return rc

    all_assets = [base_archive_name, *lang_archive_names, "parity_fixture.json", "metrics.json"]
    sums = [f"{sha256_file(out_dir / name)}  {name}" for name in all_assets]
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    print(f"Modular {args.version} pack ready in {out_dir}: base={base_archive_path.stat().st_size / (1024 * 1024):.2f} MB, compat_id={compat_id}, {len(lang_archive_names)} langs, fixture={len(fixture_rows)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
