#!/usr/bin/env python3
"""Compile pruned Stage 1 JSON lexicons + fastpath/blocklist into MWE1 v1 mwe_stage1.bin."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage1_binary import compile_language_slice, write_mwe1_bundle  # noqa: E402
from stage1_matcher import FLEX_REVERSIBLE_LANGS  # noqa: E402

ALL_12 = ("en", "es", "ca", "fr", "de", "it", "pt", "nl", "pl", "sv", "ru", "uk")


def main() -> int:
    parser = argparse.ArgumentParser(description="Compile pruned JSON Stage 1 lexicons to MWE1 v1 binary")
    parser.add_argument("--lex-dir", required=True, type=Path)
    parser.add_argument("--fastpath-blocklist", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    t0 = time.perf_counter()
    fp_bl = json.loads(args.fastpath_blocklist.read_text(encoding="utf-8"))
    aa_b = {k: {x.lower() for x in v} for k, v in fp_bl.get("aa_b", {}).items()}
    bl_active = {k: {x.lower() for x in v} for k, v in fp_bl.get("bl_active", {}).items()}

    slices: dict[str, bytes] = {}
    for lang in ALL_12:
        lex = json.loads((args.lex_dir / f"lexicon_{lang}.json").read_text(encoding="utf-8"))
        lem = json.loads((args.lex_dir / f"lemmas_{lang}.json").read_text(encoding="utf-8"))
        slices[lang] = compile_language_slice(
            lang=lang,
            lex=lex,
            lemmas=lem,
            aa_b=aa_b.get(lang, set()),
            bl_active=bl_active.get(lang, set()),
            flex_reversible_langs=FLEX_REVERSIBLE_LANGS,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    info = write_mwe1_bundle(args.out, slices)
    gz_bytes = len(gzip.compress(args.out.read_bytes(), compresslevel=6))
    print(
        f"Compiled {args.out}: raw={info['bytes'] / (1024 * 1024):.2f} MB, "
        f"gz={gz_bytes / (1024 * 1024):.2f} MB in {time.perf_counter() - t0:.2f}s"
    )
    for lang in ALL_12:
        s = info["langs"][lang]
        print(f"  {lang}: {s['bytes'] / 1024:7.1f} KB | str={s['strings']:6d} lem={s['lemmas']:6d} trie={s['trieNodes']:5d} ent={s['entries']:5d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
