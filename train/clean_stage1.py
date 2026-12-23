#!/usr/bin/env python3
"""Universal Stage 1 hygiene pass across all 12 languages (writes pruned_v2/, leaves pruned/ untouched).

Fixes four universal bugs found during the R2 real-book audit:
1. Lemma-table poisoning (Wiktionary auxiliary/grammar tag fan-out: len >= 9 or known tag words).
2. Hanging articles/determiners/contracted prepositions at the end of contiguous entries across all tiers.
3. Strict-prefix corpus_lemmatized contiguous entries, 2-function-word flex_frames, and Romance
   corpus_lemmatized reflexive_frames.
4. French 2-token auxiliary + past-participle entries (e.g. 'être fait', 'avoir perce').
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

REPO_TRAIN = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_TRAIN))
from stage1_binary import Mwe1Reader, compile_language_slice, write_mwe1_bundle  # noqa: E402
from stage1_matcher import BinaryStage1Matcher, FLEX_REVERSIBLE_LANGS  # noqa: E402

ALL_12 = ("en", "es", "ca", "fr", "de", "it", "pt", "nl", "pl", "sv", "ru", "uk")
ROMANCE = {"es", "ca", "fr", "it", "pt"}
GOLD_EVALS = {
    "en": "en_teacher", "es": "es", "ca": "ca", "fr": "fr", "de": "de", "it": "it",
    "pt": "pt_teacher", "nl": "nl_teacher", "pl": "pl", "sv": "sv", "ru": "ru", "uk": "uk",
}

HANGING_END = {
    "en": {"the", "a", "an"},
    "de": {"der", "die", "das", "ein", "eine", "einen", "einem", "einer"},
    "nl": {"de", "het", "een"},
    "sv": {"en", "ett", "den", "det", "de"},
    "es": {"el", "la", "los", "las", "un", "una", "unos", "unas", "del", "al"},
    "ca": {"el", "la", "els", "les", "un", "una", "uns", "unes", "del", "dels", "al", "als"},
    "fr": {"le", "la", "les", "un", "une", "des", "du", "au", "aux"},
    "it": {"il", "lo", "la", "i", "gli", "le", "un", "uno", "una", "del", "della", "dello", "dei", "degli", "delle", "al", "alla"},
    # Keep pt 'a', 'à', 'ao', 'da', 'do' (governed preposition / contracted prep in idioms like 'graças a', 'devido ao', 'apesar da').
    "pt": {"o", "os", "as", "um", "uma", "uns", "umas", "dos", "das"},
    "pl": set(), "ru": set(), "uk": set(),
}

CLOSED_CLASS_FLEX = {
    "non", "che", "ne", "que", "pas", "de", "di", "a", "à", "da", "in", "en",
    "per", "con", "et", "e", "o", "se", "si", "es", "el", "la", "le", "un", "no",
    "na", "po", "do", "zu", "um", "te", "van", "i", "nie", "не", "і", "и", "в", "на",
}

KNOWN_POISON_DROP = {
    "nl": {"predicaat", "attributief", "ev"},
    "fr": {"nb", "picard", "mariees"},
    "de": {"höflichkeitsform"},
    "pt": {"metaphonic"},
}

KNOWN_POISON_SELF = {
    "nl": {"zou", "zult", "zal", "alleen"},
    "fr": {"ayant", "avoir"},
    "de": {"haben"},
    "it": {"avere", "èssere", "essere"},
    "pt": {"não"},
}

FR_AUX = {"être", "avoir"}
FR_IRR_PP = {"fait", "eu", "été", "pu", "su", "vu", "dit", "mis", "pris", "perce", "percé"}

def gold_recall(lang: str, data_dir: Path, eval_dir: Path) -> tuple[float, int, int]:
    ev = GOLD_EVALS[lang]
    p = eval_dir.parent / "eval-prelabelled" / f"{ev}.json"
    if not p.is_file():
        p = eval_dir / f"{ev}.json"
    raw = json.loads(p.read_text(encoding="utf-8"))
    rows = list(raw.get("val", [])) + list(raw.get("test", []))
    lex = json.loads((data_dir / f"lexicon_{lang}.json").read_text(encoding="utf-8"))
    lem = json.loads((data_dir / f"lemmas_{lang}.json").read_text(encoding="utf-8"))
    sl = compile_language_slice(lang, lex, lem, set(), set(), FLEX_REVERSIBLE_LANGS)
    with tempfile.NamedTemporaryFile(suffix=".bin") as tf:
        write_mwe1_bundle(Path(tf.name), {lang: sl})
        matcher = BinaryStage1Matcher(lang, Mwe1Reader(Path(tf.name)).slice_for(lang))
    hit = tot = 0
    for r in rows:
        td = r["tokens"]
        ts = {int(t["id"]) for t in td}
        golds = (
            {tuple(sorted(int(x) for x in mw["tokenIds"] if int(x) in ts)) for mw in r["mwes"]}
            if "mwes" in r
            else {tuple(sorted(int(x) for x in ph["tokens"] if int(x) in ts)) for ph in r.get("phrases", []) if ph.get("type") != "name"}
        )
        golds = {g for g in golds if len(g) >= 2}
        if not golds:
            continue
        preds = {tuple(sorted(int(x) for x in h["token_ids"])) for h in matcher.match_tokens(td) if len(h["token_ids"]) >= 2}
        tot += len(golds)
        hit += len(golds & preds)
    return (hit / tot * 100.0 if tot else 0.0), hit, tot


def gz_kb(p: Path) -> float:
    return len(gzip.compress(p.read_bytes(), compresslevel=6)) / 1024.0


def main() -> int:
    parser = argparse.ArgumentParser(description="Universal Stage 1 hygiene pass")
    parser.add_argument("--src-dir", required=True, type=Path)
    parser.add_argument("--dst-dir", required=True, type=Path)
    parser.add_argument("--eval-dir", type=Path)
    parser.add_argument("--stats-out", type=Path)
    args = parser.parse_args()

    src_dir = args.src_dir
    dst_dir = args.dst_dir
    t0 = time.perf_counter()
    dst_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, dict] = {}
    total_gz_mb = 0.0

    for lang in ALL_12:
        lex = json.loads((src_dir / f"lexicon_{lang}.json").read_text(encoding="utf-8"))
        lem = json.loads((src_dir / f"lemmas_{lang}.json").read_text(encoding="utf-8"))
        rm = Counter()

        # Rule 1: Lemma-table poisoning fix
        new_lem: dict[str, list[str]] = {}
        drop_set = KNOWN_POISON_DROP.get(lang, set())
        self_set = KNOWN_POISON_SELF.get(lang, set())
        for form, vals in lem.items():
            if form in drop_set:
                rm["lem_poison_drop"] += 1
                continue
            if form in self_set or len(vals) >= 9:
                if form in vals and form not in drop_set:
                    new_lem[form] = [form]
                    rm["lem_poison_self"] += 1
                else:
                    rm["lem_poison_drop"] += 1
                continue
            new_lem[form] = vals

        # Collect functional entry prefixes for Rule 3
        func_toks = [tuple(e["tokens"]) for e in lex.get("contiguous", []) if e.get("tier") == "functional"]
        hang = HANGING_END[lang]

        new_contig = []
        for e in lex.get("contiguous", []):
            toks = tuple(str(t).lower() for t in e.get("tokens", []))
            if not toks:
                continue
            # Rule 2: Hanging article/determiner/contracted prep at end
            if toks[-1] in hang:
                rm["contig_hanging_end"] += 1
                continue
            # Rule 3a: corpus_lemmatized strict prefix of a functional entry
            if e.get("tier") == "corpus_lemmatized" and any(len(ft) > len(toks) and ft[: len(toks)] == toks for ft in func_toks):
                rm["contig_corpus_prefix"] += 1
                continue
            # Rule 4: French 2-token auxiliary + past participle
            if lang == "fr" and len(toks) == 2 and toks[0] in FR_AUX and (
                toks[1] in FR_IRR_PP or toks[1].endswith(("é", "ée", "és", "ées"))
            ):
                rm["contig_fr_aux_pp"] += 1
                continue
            # Also drop 2-word honorific "son excellence"
            if lang == "fr" and toks == ("son", "excellence"):
                rm["contig_honorific"] += 1
                continue
            new_contig.append(e)

        # Rule 3b: 2-token flex_frames where both tokens are short closed-class words
        new_flex = []
        for e in lex.get("flex_frames", []):
            toks = tuple(str(t).lower() for t in e.get("tokens", []))
            if len(toks) == 2 and toks[0] in CLOSED_CLASS_FLEX and toks[1] in CLOSED_CLASS_FLEX:
                rm["flex_2_closed"] += 1
                continue
            new_flex.append(e)

        # Rule 3c: Only drop broken Romance corpus_lemmatized reflexive verb 'aspettare' (from farsi aspettare)
        # Keep other Romance corpus_lemmatized reflexive_frames (they carry 3-7 pp of PARSEME gold recall).
        new_refl = []
        for e in lex.get("reflexive_frames", []):
            if lang == "it" and e.get("source") == "corpus_lemmatized" and e.get("verb_lemma") == "aspettare":
                rm["refl_it_aspettare"] += 1
                continue
            new_refl.append(e)

        out_lex = {
            **lex,
            "contiguous": new_contig,
            "flex_frames": new_flex,
            "reflexive_frames": new_refl,
        }
        lex_p = dst_dir / f"lexicon_{lang}.json"
        lem_p = dst_dir / f"lemmas_{lang}.json"
        lex_p.write_text(json.dumps(out_lex, ensure_ascii=False), encoding="utf-8")
        lem_p.write_text(json.dumps(new_lem, ensure_ascii=False), encoding="utf-8")

        if args.eval_dir is not None:
            r_old, h_old, t_tot = gold_recall(lang, src_dir, args.eval_dir)
            r_new, h_new, _ = gold_recall(lang, dst_dir, args.eval_dir)
        else:
            r_old = r_new = 0.0
            h_old = h_new = t_tot = 0
        b_gz = (gz_kb(lex_p) + gz_kb(lem_p)) / 1024.0
        total_gz_mb += b_gz
        report[lang] = {
            "recall_old_pct": round(r_old, 2),
            "recall_new_pct": round(r_new, 2),
            "delta_pp": round(r_new - r_old, 2),
            "hits_old": h_old,
            "hits_new": h_new,
            "gold_total": t_tot,
            "gz_mb": round(b_gz, 3),
            "removed": dict(rm),
        }
        print(
            f"[{lang}] recall {r_old:5.1f}% -> {r_new:5.1f}% ({r_new - r_old:+5.2f} pp) | "
            f"{h_old}->{h_new}/{t_tot} | gz={b_gz:.3f} MB | removed={dict(rm)}",
            flush=True,
        )

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "total_bundle_gz_mb": round(total_gz_mb, 3),
        "langs": report,
    }
    if args.stats_out is not None:
        args.stats_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[STAGE1 CLEAN DONE] total_gz={total_gz_mb:.3f} MB in {summary['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
