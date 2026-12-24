#!/usr/bin/env python3
"""Package a modular v6+ release (mwe_base with emb_core + MBPE v3, 12 delta language packs, 46-row parity_fixture.json, metrics.json, SHA256SUMS.txt)."""

from __future__ import annotations

import argparse
import gzip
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
from mbpe_tokenizer import StandaloneMbpeTokenizer  # noqa: E402
from stage1_binary import Mwe1Reader  # noqa: E402
from stage1_matcher import BinaryStage1Matcher, tokenize_surface  # noqa: E402

verify_mod = __import__("verify-release-pack")
ALL_12 = verify_mod.ALL_12


EMB_PROBE_DIMS = [0, 1, 2, 3, 32, 33, 192, 193, 376, 377, 382, 383]


def _build_stress_rows(tok: StandaloneMbpeTokenizer) -> list[dict]:
    """Deterministic 10-row stress suite covering >48 words, >62 BPE subwords, >16 hits, NFD Unicode, blocked hits, and post-16 fast_path."""
    specs = [
        # 2 long sentences (>48 words)
        ("en", "In fact by the way on the other hand at the same time as soon as possible she turned the bright light off in the quiet room while he looked forward to going back home after a long day at work in the middle of winter and they gave up trying to make up for it before night."),
        ("fr", "En fait de temps en temps au fur et à mesure tout à fait par hasard il a pris part au grand débat sur le projet de loi dans la salle principale du vieux bâtiment où tout le monde parlait en même temps sans jamais vraiment se rendre compte de son erreur grave."),
        # 2 BPE-heavy sentences (>62 subwords within <=48 words, with an early idiom so Stage 1 fires)
        ("de", "Es geht mir auf die Nerven, weil Selbstverständlichkeitsüberlegungen, Verantwortungsbewusstseinsentwicklungen, Arbeitsunfähigkeitsbescheinigungen, Telekommunikationsüberwachungsverordnung, Rindfleischetikettierungsüberwachungsaufgabenübertragungsgesetz, und plötzlich ruft er seine Mutter an."),
        ("ru", "Тем не менее, достопримечательности, сверхъестественные, взаимопонимания, железнодорожного, электростанциями, предпринимательства, сельскохозяйственного, высококвалифицированных, многофункциональных, противоречивых, самоопределения, переосмысления, она приняла участие в споре."),
        # 2 high-candidate sentences (>16 Stage 1 hits)
        ("en", "In fact, by the way, at least, at last, at first, on the other hand, in the end, in order to, as well as, as soon as, for example, for instance, of course, at all, in general, right now, all right, once more, point of view, turn off."),
        ("fr", "En fait, par contre, par hasard, au moins, au fait, en effet, en général, en tout cas, à peu près, à peine, à temps, bien sûr, de nouveau, de suite, tout à fait, tout de suite, quand même, sans doute, en outre, çà et là."),
        # 2 NFD Unicode sentences (Polish NFD ż + Spanish/French NFD combining marks)
        ("pl", "W kaz\u0307dym razie moz\u0307e juz\u0307 przyszedl, zdaje sie\u0328, z\u0307e ma racje\u0328."),
        ("es", "Despue\u0301s de an\u0303os, si\u0301, por fin tuvo lugar la reunio\u0301n y tomo\u0301 cafe\u0301."),
        # 1 blocked-hit row (all 3 English blocked canonicals: 'go to', 'close to', 'so much')
        ("en", "She wanted to go to the park close to home so much, and by the way she turned the light off."),
        # 1 post-16 fast_path overflow row ('at any rate' appears after 20 active non-fast-path hits)
        ("en", "In fact on the other hand at least at last in the end in order to as well as for instance of course at all right now all right once more point of view look out at any rate."),
    ]
    out: list[dict] = []
    for lang, text in specs:
        surf = tokenize_surface(text)
        words = [str(t["form"]) for t in surf]
        token_ids = [int(t["id"]) for t in surf]
        is_punct = [bool(t["isPunct"]) for t in surf]
        input_ids, attn, spans, kept = tok.encode_words(words, token_ids)
        out.append({
            "lang": lang,
            "text": text,
            "words": words,
            "token_ids": token_ids,
            "is_punct": is_punct,
            "input_ids": input_ids,
            "attention_mask": attn,
            "word_spans": spans,
            "kept_token_ids": kept,
        })
    return out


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
    info.mtime = 0
    with src.open("rb") as fh:
        tf.addfile(info, fh)


def write_deterministic_targz(archive_path: Path, src_dir: Path, files: tuple[str, ...]) -> None:
    with archive_path.open("wb") as raw_fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, mtime=0) as gz_fh:
            with tarfile.open(fileobj=gz_fh, mode="w") as tf:
                for req in files:
                    add_regular_file(tf, src_dir / req, req)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default="v10")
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
    core_emb = Emb4Reader(core_emb_path)
    tok = StandaloneMbpeTokenizer(base_dir / "mwe_bpe.bin")

    master_thresh = json.loads(args.thresholds.read_text(encoding="utf-8"))
    base_cfg = {
        "schema_version": int(master_thresh["schema_version"]),
        "model_version": args.version,
        "compat_id": "",
        "seq_len": int(master_thresh["seq_len"]),
        "max_words": int(master_thresh["max_words"]),
        "max_cands": int(master_thresh["max_cands"]),
        "struct_feat_dim": int(master_thresh["struct_feat_dim"]),
        "hidden_size": int(master_thresh["hidden_size"]),
        "early_exit_tau": float(master_thresh["early_exit_tau"]),
        "early_exit_ov_max": float(master_thresh["early_exit_ov_max"]),
        "languages": list(ALL_12),
    }
    compat_id = verify_mod.compute_compat_id(base_dir, base_cfg)
    base_cfg["compat_id"] = compat_id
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
    src_rows = json.loads(args.source_fixture.read_text(encoding="utf-8")) + _build_stress_rows(tok)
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
        tens, vh, fp_hits = verify_mod.encode_tensors(row, s1_hits)
        kept = [int(x) for x in row["kept_token_ids"]]
        if not vh and not cfg["use_ov"]:
            pool = [{"token_ids": h["token_ids"], "score": 100.0} for h in fp_hits]
            phrases = sorted(sorted(c["token_ids"]) for c in verify_mod.dedup_by_score(pool))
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
            for h in fp_hits:
                s1_w.update(h["_wis"])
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
            pool = [{"token_ids": h["token_ids"], "score": 100.0} for h in fp_hits]
            s1_keys = {tuple(h["token_ids"]) for h in fp_hits}
            for i, h in enumerate(vh):
                s1_keys.add(tuple(h["token_ids"]))
                sc = float(cand_use[0, i])
                if sc >= float(cfg["s1_th"]):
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

        # Probe up to 2 core tokens, 2 delta tokens, and OOV (999999) across blocks 0, 1, 6, 11.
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
        probe_ids = core_probes + delta_probes + [3, 999999]
        probe_vals = []
        for pid in probe_ids:
            full_vec = emb_reader.dequantize_token_with_fallback_list(pid, core_emb)
            probe_vals.append([round(full_vec[d], 7) for d in EMB_PROBE_DIMS])

        fixture_rows.append(
            {
                **row,
                "stage1_spans": sorted(sorted(h["token_ids"]) for h in s1_hits),
                "phrases": phrases,
                "emb_probe_token_ids": probe_ids,
                "emb_probe_dims": EMB_PROBE_DIMS,
                "emb_probe_values": probe_vals,
            }
        )

    fixture_path = out_dir / "parity_fixture.json"
    fixture_path.write_text(json.dumps(fixture_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Sanity-check fixture coverage invariants (blocked hits and post-16 fast_path overflow).
    total_blocked = 0
    found_post16_fp = False
    for fr in fixture_rows:
        toks = [{"id": int(tid), "form": str(w), "isPunct": bool(p)} for tid, w, p in zip(fr["token_ids"], fr["words"], fr["is_punct"])][: verify_mod.MAX_WORDS]
        hits = [h for h in matchers[fr["lang"]].match_tokens(toks) if len(h["token_ids"]) >= 2]
        non_fp = 0
        for h in hits:
            if h["is_blocked"]:
                total_blocked += 1
            elif h["is_fast_path"]:
                if non_fp >= verify_mod.MAX_CANDS:
                    found_post16_fp = True
            else:
                non_fp += 1
    assert total_blocked > 0, "Expected at least one is_blocked Stage 1 hit in parity_fixture.json"
    assert found_post16_fp, "Expected at least one is_fast_path hit occurring after >= MAX_CANDS active neural hits"

    base_archive_name = f"contauri-mwe-base-{args.version}.tar.gz"
    base_archive_path = out_dir / base_archive_name
    write_deterministic_targz(base_archive_path, base_dir, verify_mod.BASE_REQUIRED_FILES)

    lang_archive_names: list[str] = []
    for lang in ALL_12:
        name = f"contauri-mwe-lang-{lang}-{args.version}.tar.gz"
        lang_archive_names.append(name)
        write_deterministic_targz(out_dir / name, langs_dir / lang, verify_mod.LANG_REQUIRED_FILES)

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
