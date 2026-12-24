#!/usr/bin/env python3
"""Binary MWE1 v1 Stage 1 matcher with declarative 12-language morphosyntax."""

from __future__ import annotations

import re
import unicodedata

from stage1_binary import (
    FLAG_BASIC_MOTION,
    FLAG_BLOCKED,
    FLAG_FAST_PATH,
    FLAG_REFL_SEP,
    Mwe1LanguageSlice,
    NO_ENTRY,
    NO_TOKEN,
    SLOT_GAP,
    SLOT_POSS,
    SLOT_REFL,
    TIERS,
    TIER_PRIORITY_BY_CODE,
    unpack_ratio,
)

def _combining_mark_class() -> str:
    """Build a compact regex character-class body for Unicode combining marks (category M*)."""
    ranges: list[tuple[int, int]] = []
    start: int | None = None
    prev = -2
    for cp in range(0x110000):
        if unicodedata.category(chr(cp)).startswith("M"):
            if start is None:
                start = cp
            elif cp != prev + 1:
                ranges.append((start, prev))
                start = cp
            prev = cp
    if start is not None:
        ranges.append((start, prev))
    return "".join(
        chr(a) if a == b else f"{chr(a)}-{chr(b)}"
        for a, b in ranges
    )


_COMBINING_MARKS = _combining_mark_class()
_WORD_LETTER = rf"(?:[^\W\d_]|[{_COMBINING_MARKS}])"
SURFACE_RE = re.compile(
    rf"{_WORD_LETTER}+(?:[·'\u2019-]{_WORD_LETTER}+)*|\d+(?:[.,:/-]\d+)*|[^\s\w{_COMBINING_MARKS}]",
    re.UNICODE,
)
WORD_CHAR_RE = re.compile(rf"[\w{_COMBINING_MARKS}]", re.UNICODE)
CLAUSE_BREAK_CHARS = set(",;:.!?()—–\"«»“”„‟")

POSS_TOKENS = {"my", "your", "his", "her", "its", "our", "their", "thy"}
REFL_EN_TOKENS = {"myself", "yourself", "himself", "herself", "itself", "ourselves", "yourselves", "themselves"}

REFL_TOKENS_BY_LANG = {
    "de": {"sich", "mich", "dich", "uns", "euch"},
    "nl": {"zich", "me", "je", "ons", "jullie", "mezelf", "jezelf", "zichzelf", "onszelf"},
    "sv": {"sig", "mig", "dig", "oss", "er"},
    "es": {"me", "te", "se", "nos", "os"},
    "ca": {"em", "et", "es", "ens", "us", "me", "te", "se"},
    "fr": {"me", "te", "se", "nous", "vous", "m", "t", "s"},
    "it": {"mi", "ti", "si", "ci", "vi"},
    "pt": {"me", "te", "se", "nos", "vos"},
    "pl": {"się", "sobie"},
    "ru": set(),
    "uk": set(),
    "en": set(),
}

ALLOMORPHS_BY_LANG = {
    "uk": {
        "в": ["в", "у"], "у": ["у", "в"],
        "з": ["з", "із", "зі"], "із": ["із", "з", "зі"], "зі": ["зі", "з", "із"],
    },
    "ru": {
        "в": ["в", "во"], "во": ["во", "в"],
        "с": ["с", "со"], "со": ["со", "с"],
        "к": ["к", "ко"], "ко": ["ко", "к"],
        "о": ["о", "об", "обо"], "об": ["об", "о", "обо"], "обо": ["обо", "о", "об"],
        "из": ["из", "изо"], "изо": ["изо", "из"],
        "от": ["от", "ото"], "ото": ["ото", "от"],
        "под": ["под", "подо"], "подо": ["подо", "под"],
        "над": ["над", "надо"], "надо": ["надо", "над"],
        "перед": ["перед", "передо"], "передо": ["передо", "перед"],
    },
    "pl": {
        "w": ["w", "we"], "we": ["we", "w"],
        "z": ["z", "ze"], "ze": ["ze", "z"],
        "od": ["od", "ode"], "ode": ["ode", "od"],
        "pod": ["pod", "pode"], "pode": ["pode", "pod"],
        "przed": ["przed", "przede"], "przede": ["przede", "przed"],
        "nad": ["nad", "nade"], "nade": ["nade", "nad"],
        "bez": ["bez", "beze"], "beze": ["beze", "bez"],
    },
}

# Only clitics that can belong inside an idiom (never d', n', qu', c', j').
ROMANCE_APOSTROPHE_PREFIXES = ("l'", "s'", "m'", "t'", "l’", "s’", "m’", "t’")
ROMANCE_ENCLITIC_SUFFIXES = {
    "es": ("me", "te", "se", "nos", "os", "lo", "la", "le"),
    "ca": ("-se", "-me", "-te", "-nos", "-vos", "-lo", "-la", "-ho", "-hi", "-en"),
    "it": ("si", "mi", "ti", "ci", "vi"),
    "pt": ("-se", "-me", "-te", "-nos", "-vos", "-lo", "-la", "-los", "-las", "-lhe", "-lhes"),
}
FLEX_REVERSIBLE_LANGS = {"de", "nl", "uk", "ru", "pl"}
SEPARABLE_REFL_LANGS = {"de", "nl"}


def norm_word(text: str) -> str:
    d = unicodedata.normalize("NFD", text.replace("İ", "i"))
    out: list[str] = []
    last_base = ""
    for ch in d:
        if ch == "\u0301" and last_base and "\u0400" <= last_base <= "\u04ff":
            continue
        if not unicodedata.combining(ch):
            last_base = ch
        out.append(ch)
    return unicodedata.normalize("NFC", "".join(out)).replace("\u2019", "'").replace("\u2018", "'").lower()


def tokenize_surface(text: str) -> list[dict[str, object]]:
    out = []
    next_id = 1
    for m in SURFACE_RE.finditer(text):
        form = m.group(0)
        out.append({"id": next_id, "form": form, "isPunct": not bool(WORD_CHAR_RE.search(form))})
        next_id += 1
    return out


def format_phrase(words_by_id: dict[int, str], token_ids: list[int]) -> tuple[str, bool]:
    sorted_ids = sorted(token_ids)
    runs: list[list[str]] = []
    cur: list[str] = []
    prev_id = None
    for tid in sorted_ids:
        w = words_by_id.get(tid, "")
        if not w:
            continue
        if prev_id is None or tid == prev_id + 1:
            cur.append(w)
        else:
            runs.append(cur)
            cur = [w]
        prev_id = tid
    if cur:
        runs.append(cur)
    return " \u2026 ".join(" ".join(r) for r in runs), (len(runs) > 1)


def uk_regular_verb_fallback(word: str) -> list[str]:
    if len(word) < 5:
        return []
    out: list[str] = []
    for suf in ("лася", "лося", "лися", "ється", "ються", "яться", "аться"):
        if word.endswith(suf) and len(word) > len(suf) + 2:
            stem = word[: -len(suf)]
            if suf.startswith("л"):
                out.append(stem + "тися")
                out.append(stem + "ти")
            else:
                out.extend([stem + "атися", stem + "итися", stem + "ити", stem + "ати"])
            return out
    for suf in ("ла", "ло", "ли"):
        if word.endswith(suf) and len(word) > len(suf) + 2:
            out.append(word[: -len(suf)] + "ти")
            return out
    if word.endswith("в") and len(word) >= 6:
        out.append(word[:-1] + "ти")
    return out


class BinaryStage1Matcher:
    def __init__(self, lang: str, sl: Mwe1LanguageSlice) -> None:
        self.lang = lang
        self.sl = sl
        self.allomorphs = ALLOMORPHS_BY_LANG.get(lang, {})
        self.refl_tokens = REFL_TOKENS_BY_LANG.get(lang, set())
        self.max_len = 6

    def _add_unique(self, out: list[int], seen: set[int], wid: int) -> None:
        if wid >= 0 and wid not in seen:
            seen.add(wid)
            out.append(wid)

    def candidate_ids(self, surface_norm: str) -> list[int]:
        out: list[int] = []
        seen: set[int] = set()
        if surface_norm in self.allomorphs:
            for alt in self.allomorphs[surface_norm]:
                self._add_unique(out, seen, self.sl.find_string_id(alt))
            return out

        surf_id = self.sl.find_string_id(surface_norm)
        lems = self.sl.get_lemmas(surf_id) if surf_id >= 0 else []
        if not lems:
            self._add_unique(out, seen, surf_id)
            if self.lang == "uk":
                for alt in uk_regular_verb_fallback(surface_norm):
                    self._add_unique(out, seen, self.sl.find_string_id(alt))
        else:
            if surf_id in lems:
                for lid in lems:
                    self._add_unique(out, seen, lid)
            else:
                self._add_unique(out, seen, surf_id)
                for lid in lems:
                    self._add_unique(out, seen, lid)

        if self.lang == "ru" and "ё" in surface_norm:
            alt = surface_norm.replace("ё", "е")
            alt_id = self.sl.find_string_id(alt)
            self._add_unique(out, seen, alt_id)
            if alt_id >= 0:
                for lid in self.sl.get_lemmas(alt_id):
                    self._add_unique(out, seen, lid)

        if self.lang in ("fr", "ca", "it"):
            for pref in ROMANCE_APOSTROPHE_PREFIXES:
                if surface_norm.startswith(pref) and len(surface_norm) > len(pref) + 1:
                    tail = surface_norm[len(pref):]
                    tail_id = self.sl.find_string_id(tail)
                    self._add_unique(out, seen, tail_id)
                    if tail_id >= 0:
                        for lid in self.sl.get_lemmas(tail_id):
                            self._add_unique(out, seen, lid)
                    break

        sufs = ROMANCE_ENCLITIC_SUFFIXES.get(self.lang)
        if sufs:
            for suf in sufs:
                is_hyphen = suf.startswith("-")
                min_base = 2 if is_hyphen else 3
                if surface_norm.endswith(suf) and len(surface_norm) >= len(suf) + min_base:
                    base = surface_norm[: -len(suf)]
                    if is_hyphen:
                        base_id = self.sl.find_string_id(base)
                        self._add_unique(out, seen, base_id)
                        if base_id >= 0:
                            for lid in self.sl.get_lemmas(base_id):
                                self._add_unique(out, seen, lid)
                        break
                    if self.lang == "es" and base.endswith(("ando", "iendo", "ándo", "iéndo")):
                        es_base = base.replace("ándo", "ando").replace("iéndo", "iendo")
                        base_id = self.sl.find_string_id(es_base)
                        self._add_unique(out, seen, base_id)
                        if base_id >= 0:
                            for lid in self.sl.get_lemmas(base_id):
                                self._add_unique(out, seen, lid)
                        break
                    if (self.lang == "it" and len(base) >= 3) or base.endswith(("ar", "er", "ir", "re")):
                        if self.lang == "it" and not base.endswith("e"):
                            self._add_unique(out, seen, self.sl.find_string_id(base + "e"))
                        else:
                            self._add_unique(out, seen, self.sl.find_string_id(base))
                        base_id = self.sl.find_string_id(base)
                        if base_id >= 0:
                            for lid in self.sl.get_lemmas(base_id):
                                self._add_unique(out, seen, lid)
                        break
        return out

    def match_tokens(self, tokens: list[dict[str, object]]) -> list[dict[str, object]]:
        words_by_id = {int(t["id"]): str(t["form"]) for t in tokens if not t.get("isPunct")}
        word_items: list[tuple[int, int, str, list[int], set[int]]] = []
        clause_breaks = [False] * len(tokens)
        for full_idx, t in enumerate(tokens):
            form = str(t["form"])
            if t.get("isPunct"):
                if any(ch in CLAUSE_BREAK_CHARS for ch in form):
                    clause_breaks[full_idx] = True
                continue
            wn = norm_word(form)
            cids = self.candidate_ids(wn)
            word_items.append((full_idx, int(t["id"]), wn, cids, set(cids)))

        def has_break(full_a: int, full_b: int) -> bool:
            lo, hi = (full_a, full_b) if full_a < full_b else (full_b, full_a)
            for k in range(lo + 1, hi):
                if clause_breaks[k]:
                    return True
            return False

        def is_cf(full_idx: int) -> bool:
            if full_idx >= len(tokens) - 1:
                return True
            return clause_breaks[full_idx + 1]

        found: dict[tuple[int, ...], dict[str, object]] = {}

        def record(
            tids: list[int],
            canon_id: int,
            flags: int,
            ratio_u16: int,
            is_disc: bool,
            clause_final: bool,
            is_slot_or_refl: bool = False,
            allow_fast_path: bool = False,
            allow_basic_motion: bool = False,
        ) -> None:
            key = tuple(sorted(tids))
            tcode = flags & 0x0F
            prio = TIER_PRIORITY_BY_CODE[tcode]
            ratio = unpack_ratio(ratio_u16)
            prev = found.get(key)
            if prev is None or prio > prev["_prio"] or (prio == prev["_prio"] and ratio > float(prev["idiom_ratio"])):
                phrase, disc = format_phrase(words_by_id, list(key))
                found[key] = {
                    "token_ids": list(key),
                    "phrase": phrase,
                    "is_disc": disc or is_disc,
                    "tier": TIERS[tcode],
                    "canonical": self.sl.get_string(canon_id),
                    "is_clause_final": clause_final,
                    "idiom_ratio": ratio,
                    "is_basic_motion": bool(allow_basic_motion and (flags & FLAG_BASIC_MOTION)),
                    "is_slot_or_refl": is_slot_or_refl,
                    "is_fast_path": bool(allow_fast_path and not (disc or is_disc) and (flags & FLAG_FAST_PATH)),
                    "is_blocked": bool(flags & FLAG_BLOCKED),
                    "_prio": prio,
                }

        n_words = len(word_items)

        # 1) Contiguous trie
        for sw in range(n_words):
            full_s, tid_s, _, cids_s, _ = word_items[sw]
            active: list[int] = []
            seen_n: set[int] = set()
            for wid in cids_s:
                nxt = self.sl.trie_step(0, wid)
                if nxt >= 0 and nxt not in seen_n:
                    seen_n.add(nxt)
                    active.append(nxt)
            if not active:
                continue
            cur_tids = [tid_s]
            prev_full = full_s
            for step in range(1, self.max_len):
                pw = sw + step
                if pw >= n_words:
                    break
                full_p, tid_p, _, cids_p, _ = word_items[pw]
                if has_break(prev_full, full_p):
                    break
                next_active: list[int] = []
                seen_na: set[int] = set()
                for node in active:
                    for wid in cids_p:
                        nxt = self.sl.trie_step(node, wid)
                        if nxt >= 0 and nxt not in seen_na:
                            seen_na.add(nxt)
                            next_active.append(nxt)
                if not next_active:
                    break
                cur_tids.append(tid_p)
                prev_full = full_p
                best_idx = NO_ENTRY
                best_prio = -1
                for node in next_active:
                    _, _, eidx = self.sl.trie_node(node)
                    if eidx != NO_ENTRY:
                        _, eflags, _ = self.sl.contig_entry(eidx)
                        p = TIER_PRIORITY_BY_CODE[eflags & 0x0F]
                        if best_idx == NO_ENTRY or p > best_prio:
                            best_idx = eidx
                            best_prio = p
                if best_idx != NO_ENTRY:
                    cid, eflags, eratio = self.sl.contig_entry(best_idx)
                    record(cur_tids, cid, eflags, eratio, is_disc=False, clause_final=is_cf(full_p), allow_fast_path=True, allow_basic_motion=True)
                active = next_active

        # 2) Slot templates (English)
        if self.sl.slot_count > 0:
            for sw in range(n_words):
                cands = []
                for wid in word_items[sw][3]:
                    cands.extend(self.sl.slots_for_head(wid))
                for _hid, cid, t_start, t_len, flags, ratio_u16 in cands:
                    pat = self.sl.slot_pattern(t_start, t_len)

                    def match_pat(wi: int, pi: int, matched: list[int], last_full: int) -> None:
                        if pi == len(pat):
                            is_d = len(matched) >= 2 and (matched != list(range(matched[0], matched[0] + len(matched))))
                            record(matched, cid, flags, ratio_u16, is_disc=is_d, clause_final=is_cf(last_full), is_slot_or_refl=True)
                            return
                        if wi >= n_words:
                            return
                        full_w, tid_w, wn_w, _, keyset_w = word_items[wi]
                        if last_full >= 0 and has_break(last_full, full_w):
                            return
                        tok = pat[pi]
                        if tok == SLOT_POSS:
                            if wn_w in POSS_TOKENS:
                                match_pat(wi + 1, pi + 1, matched + [tid_w], full_w)
                        elif tok == SLOT_REFL:
                            if wn_w in REFL_EN_TOKENS:
                                match_pat(wi + 1, pi + 1, matched + [tid_w], full_w)
                        elif tok == SLOT_GAP:
                            for skip in (1, 2, 3):
                                nw = wi + skip
                                if nw >= n_words or has_break(last_full, word_items[nw][0]):
                                    break
                                match_pat(nw, pi + 1, matched, last_full)
                        elif tok in keyset_w:
                            match_pat(wi + 1, pi + 1, matched + [tid_w], full_w)

                    match_pat(sw, 0, [], -1)

        # 3) Separable / particle verb frames (en, de, nl, sv)
        if self.sl.sep_count > 0:
            for i in range(n_words):
                full_i, tid_i, _, cids_i, _ = word_items[i]
                by_part: dict[int, tuple[int, int, int, int, int, int]] = {}
                for wid in cids_i:
                    for row in self.sl.sep_for_verb(wid):
                        pid = row[1]
                        if pid not in by_part or row[3] > by_part[pid][3]:
                            by_part[pid] = row
                if not by_part:
                    continue
                max_g = max(r[3] for r in by_part.values())
                for j in range(i + 1, min(n_words, i + max_g + 2)):
                    full_j, tid_j, wn_j, _, _ = word_items[j]
                    if has_break(full_i, full_j):
                        break
                    p_id = self.sl.find_string_id(wn_j)
                    if p_id < 0:
                        continue
                    hit = by_part.get(p_id)
                    if hit is None or (j - i - 1) > hit[3]:
                        continue
                    _, _, cid, _mg, flags, ratio_u16 = hit
                    cf = is_cf(full_j)
                    if (j - i - 1) > 0 or tuple(sorted((tid_i, tid_j))) not in found:
                        record([tid_i, tid_j], cid, flags, ratio_u16, is_disc=(j - i - 1 > 0), clause_final=cf, allow_basic_motion=True)
                    if self.lang in SEPARABLE_REFL_LANGS and (flags & FLAG_REFL_SEP):
                        for r_idx in range(i + 1, j):
                            if word_items[r_idx][2] in self.refl_tokens:
                                record([tid_i, word_items[r_idx][1], tid_j], cid, flags, ratio_u16, is_disc=True, clause_final=cf, is_slot_or_refl=True, allow_basic_motion=True)
                                break

        # 4) Reflexive verb frames
        if self.refl_tokens and self.sl.refl_count > 0:
            for i in range(n_words):
                full_i, tid_i, _, cids_i, _ = word_items[i]
                refl_entry = None
                for wid in cids_i:
                    refl_entry = self.sl.refl_for_verb(wid)
                    if refl_entry is not None:
                        break
                if refl_entry is None:
                    continue
                _, cid, flags, ratio_u16 = refl_entry
                for j in range(i + 1, min(n_words, i + 7)):
                    full_j, tid_j, wn_j, _, _ = word_items[j]
                    if has_break(full_i, full_j):
                        break
                    if wn_j in self.refl_tokens:
                        record([tid_i, tid_j], cid, flags, ratio_u16, is_disc=(j - i - 1 > 0), clause_final=is_cf(full_j), is_slot_or_refl=True)
                        break
                for j in range(i - 1, max(-1, i - 7), -1):
                    full_j, tid_j, wn_j, _, _ = word_items[j]
                    if has_break(full_j, full_i):
                        break
                    if wn_j in self.refl_tokens:
                        record([tid_j, tid_i], cid, flags, ratio_u16, is_disc=(i - j - 1 > 0), clause_final=is_cf(full_i), is_slot_or_refl=True)
                        break

        # 5) Flexible 2-3 token frames
        if self.sl.flex_count > 0:
            allomorph_id_cache: dict[int, set[int]] = {}

            def expand_allomorph_ids(tok_id: int) -> set[int]:
                if tok_id not in allomorph_id_cache:
                    s = self.sl.get_string(tok_id)
                    alts = self.allomorphs.get(s)
                    if alts:
                        allomorph_id_cache[tok_id] = {x for a in alts if (x := self.sl.find_string_id(a)) >= 0}
                    else:
                        allomorph_id_cache[tok_id] = {tok_id}
                return allomorph_id_cache[tok_id]

            for i in range(n_words):
                full_i, tid_i, _, cids_i, _ = word_items[i]
                f_cands = []
                for wid in cids_i:
                    f_cands.extend(self.sl.flex_for_head(wid))
                for _hid, tok1, tok2, cid, mg, flags, ratio_u16, _pad in f_cands:
                    if tok2 == NO_TOKEN:
                        t_keys = expand_allomorph_ids(tok1)
                        for j in range(i + 1, min(n_words, i + mg + 2)):
                            full_j, tid_j, _, _, keyset_j = word_items[j]
                            if has_break(full_i, full_j):
                                break
                            if t_keys & keyset_j:
                                record([tid_i, tid_j], cid, flags, ratio_u16, is_disc=(j - i - 1 > 0), clause_final=is_cf(full_j))
                                break
                    else:
                        t1_k = expand_allomorph_ids(tok1)
                        t2_k = expand_allomorph_ids(tok2)
                        for j in range(i + 1, min(n_words, i + mg + 2)):
                            full_j, tid_j, _, _, keyset_j = word_items[j]
                            if has_break(full_i, full_j):
                                break
                            if t1_k & keyset_j:
                                for k in range(j + 1, min(n_words, j + mg + 2)):
                                    full_k, tid_k, _, _, keyset_k = word_items[k]
                                    if has_break(full_j, full_k):
                                        break
                                    if t2_k & keyset_k:
                                        record([tid_i, tid_j, tid_k], cid, flags, ratio_u16, is_disc=((j - i - 1 > 0) or (k - j - 1 > 0)), clause_final=is_cf(full_k))
                                        break
                                break

        for v in found.values():
            v.pop("_prio", None)
        return list(found.values())


def _is_semicolon_token(tok: dict) -> bool:
    return bool(tok.get("isPunct")) and ";" in str(tok.get("form", ""))


def split_semicolon_clauses(tokens: list[dict]) -> list[list[dict]]:
    """Split a tokenized sentence into non-empty clauses delimited by ';' punctuation tokens."""
    if not any(_is_semicolon_token(t) for t in tokens):
        return [tokens] if tokens else []
    clauses: list[list[dict]] = []
    cur: list[dict] = []
    for tok in tokens:
        if _is_semicolon_token(tok):
            if cur:
                clauses.append(cur)
                cur = []
        else:
            cur.append(tok)
    if cur:
        clauses.append(cur)
    return clauses


def clause_slice_for(tokens: list[dict], tap_index: int) -> list[dict]:
    """Return the ';'-delimited clause containing tap_index, mirroring SentencePhraseResolver.kt."""
    if not tokens or tap_index < 0 or tap_index >= len(tokens):
        return tokens
    if not any(_is_semicolon_token(t) for t in tokens):
        return tokens
    start = 0
    for i in range(tap_index, -1, -1):
        if _is_semicolon_token(tokens[i]):
            start = i + 1
            break
    end = len(tokens)
    for i in range(tap_index + 1, len(tokens)):
        if _is_semicolon_token(tokens[i]):
            end = i
            break
    sliced = tokens[start:end]
    return sliced if sliced else tokens
