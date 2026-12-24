#!/usr/bin/env python3
"""Declarative 12-language Stage 1 lexicon compiler + automatic lemma pruning + 36-case self-test."""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

REPO_TRAIN = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_TRAIN))
from stage1_binary import Mwe1Reader, compile_language_slice, write_mwe1_bundle  # noqa: E402
from stage1_matcher import (  # noqa: E402
    ALLOMORPHS_BY_LANG,
    BinaryStage1Matcher,
    FLEX_REVERSIBLE_LANGS,
    REFL_TOKENS_BY_LANG,
    uk_regular_verb_fallback,
)

BAD_TAGS = {"vulgar", "offensive", "slur", "derogatory", "initialism", "acronym", "taxonomic", "binomial", "translingual", "ethnic-slur"}
HARD_BAD_CATS = ("taxonom", "species", "initialism", "acronym", "vulgar", "offensive", "slur", "proper noun", "noms propres", "sigles", "abréviations", "abreviations")
FR_TAXON_CATS = (
    "animaux en français", "plantes en français", "oiseaux en français", "poissons en français",
    "insectes en français", "champignons en français", "mammifères en français", "fleurs en français",
    "arbres en français", "reptiles en français", "mollusques en français", "crustacés en français",
    "espèces", "substances chimiques", "composés chimiques", "maladies en français",
    "zoologie", "botanique", "chimie", "entomologie", "ornithologie", "ichtyologie",
    "mycologie", "biologie", "minéralogie", "géologie", "astronomie", "pharmacologie",
    "toponymes", "gentilés",
)

def _tokenize_surface(text: str) -> list[dict]:
    out = []
    for idx, m in enumerate(SURFACE_RE.finditer(text), start=1):
        form = m.group(0)
        out.append({"id": idx, "form": form, "isPunct": not bool(WORD_CHAR_RE.search(form))})
    return out

def _is_hard_bad_entry(senses: list[dict], top_cats: list[str], pos: str) -> bool:
    if pos == "name":
        return True
    cats = list(top_cats)
    s_tags: set[str] = set()
    for s in senses:
        for t in s.get("tags", []) or []: s_tags.add(str(t).lower())
        for t in s.get("raw_tags", []) or []: s_tags.add(str(t).lower())
        for c in s.get("categories", []) or []:
            cats.append(str(c.get("name", "") if isinstance(c, dict) else c).lower())
    if (s_tags & BAD_TAGS) or any(sub in c for c in cats for sub in HARD_BAD_CATS):
        return True
    return False

def _is_fr_taxon_nominal(senses: list[dict], top_cats: list[str], pos: str) -> bool:
    cats = list(top_cats)
    for s in senses:
        for c in s.get("categories", []) or []:
            cats.append(str(c.get("name", "") if isinstance(c, dict) else c).lower())
    if pos != "noun" and not any("locution nominale" in c or "locutions nominales" in c for c in cats):
        return False
    return any(tx in c for c in cats for tx in FR_TAXON_CATS)

def _is_bad_tokens(toks: list[str]) -> bool:
    if not toks or all(len(t) <= 1 for t in toks):
        return True
    if any(re.search(r"[²³⁴⁵⁶⁷⁸⁹⁰]", t) for t in toks):
        return True
    return len(toks) == 2 and toks[0] == "a" and toks[1] == "m"

# Runtime paths configured by main() CLI arguments.
KAIKKI_DIR = Path(".")
TRAIN_JSONL = Path(".")
EVAL_DIR = Path(".")
OUT_DIR = Path(".")
PRUNED_DIR = Path(".")

ALL_12 = ("en", "es", "ca", "fr", "de", "it", "pt", "nl", "pl", "sv", "ru", "uk")
NATIVE_DUMP_LANGS = {"de", "es", "fr", "it", "pt", "nl", "pl", "ru"}

from stage1_matcher import SURFACE_RE, WORD_CHAR_RE
HAS_DIGIT_RE = re.compile(r"\d")
FORM_PREFIX_RE = re.compile(r"^[a-zA-Z ]+:\s*")

OPEN_CLASS_POS = {"verb", "noun", "adj", "adv"}
CLOSED_CLASS_POS = {"prep", "conj", "det", "pron", "particle", "postp"}
SKIP_MWE_POS = {"name", "character", "symbol", "punct", "proverb", "abbrev", "num", "contraction"}
SKIP_FORM_TAGS = {
    "table-tags", "inflection-template", "class", "romanization", "canonical",
    "hyphenation", "archaic", "obsolete", "misspelling", "letter", "nonstandard",
    "eye-dialect", "rare", "alternative", "dated", "abbreviation", "auxiliary",
}
STALE_SENSE_TAGS = {"archaic", "obsolete", "historical", "rare"}
IDIOM_TAGS = {"idiomatic", "figurative", "set phrase", "slang", "fixed", "locución", "locution", "idiom", "modismo", "locuzione"}
NOUN_KEEP_TAGS = IDIOM_TAGS | {"colloquial"}
FUNCTIONAL_POS = {"prep", "conj", "adv", "prep_phrase", "det", "pron", "particle"}
KEEP_MWE_POS = {"verb", "phrase", "adj", "intj"} | FUNCTIONAL_POS

EN_PARTICLES = {
    "up", "down", "out", "in", "on", "off", "away", "back", "over", "through",
    "about", "around", "along", "apart", "aside", "forth", "forward", "together",
    "under", "across", "by", "round",
}
SV_PARTICLES = {
    "av", "bort", "efter", "fram", "förbi", "i", "igen", "ihop", "in", "med",
    "ner", "om", "på", "till", "undan", "upp", "ur", "ut", "över", "för",
}
EN_BASIC_MOTION_VERBS = {
    "go", "come", "walk", "run", "sit", "stand", "look", "turn", "move", "step",
    "head", "drive", "ride", "climb", "fall", "jump", "leap", "get", "put", "take",
    "bring", "hold", "keep", "stay", "lie", "bend", "lean", "reach", "stare", "glance",
}
EN_BASIC_MOTION_PREPS = {
    "away", "out", "in", "down", "up", "at", "to", "into", "from", "back", "on", "off", "over", "by",
}
POSS_WORDS = {"one's", "one’s", "ones"}
REFL_WORDS = {"oneself"}

OPEN_SLOT_WORDS = {
    "en": {"someone", "something", "sb", "sth", "somebody", "anything", "someone's", "somebody's"},
    "de": {"jemanden", "jemandem", "jemandes", "jemand", "etwas", "jd", "jdn", "jdm", "etw", "irgendetwas", "irgendjemand"},
    "nl": {"iemand", "iets", "iemands"},
    "sv": {"någon", "något", "ngn", "ngt", "någons"},
    "es": {"alguien", "algo"},
    "ca": {"algú", "quelcom", "cosa"},
    "fr": {"quelqu'un", "quelque", "chose", "qn", "qch"},
    "it": {"qualcuno", "qualcosa"},
    "pt": {"alguém", "algo"},
    "pl": {"kogoś", "komuś", "kimś", "coś", "czegoś", "czemuś", "czymś"},
    "ru": {"кого-то", "что-то", "кому-то", "чему-то", "кого-нибудь", "что-нибудь"},
    "uk": {"когось", "щось", "комусь", "чомусь", "кимсь", "чимсь", "кого-небудь", "що-небудь"},
}
HANGING_ARTICLES = {
    "en": {"the", "a", "an"},
    "de": {"der", "die", "das", "ein", "eine", "einen", "einem", "einer"},
    "nl": {"de", "het", "een"},
    "sv": {"en", "ett", "den", "det", "de"},
    "es": {"el", "la", "los", "las", "un", "una", "unos", "unas"},
    "ca": {"el", "la", "els", "les", "un", "una", "uns", "unes"},
    "fr": {"le", "la", "les", "un", "une", "des"},
    "it": {"il", "lo", "la", "i", "gli", "le", "un", "uno", "una"},
    "pt": {"o", "a", "os", "as", "um", "uma", "uns", "umas"},
    "pl": set(), "ru": set(), "uk": set(),
}
UK_PARL_BOILERPLATE = {
    ("чинний", "законодавство"), ("внесений", "проект"), ("закон", "україна"),
    ("верховний", "рада"), ("народний", "депутат"), ("народний", "депутата"),
    ("кабінет", "міністр"), ("голова", "комітет"), ("порядку", "денний"),
    ("порядок", "денний"), ("у", "середній"), ("в", "середній"),
    ("на", "південь"), ("на", "північ"), ("на", "схід"), ("на", "захід"),
    ("проекту", "закон"), ("проект", "закон"),
}
UK_NOISE_HEADS = {"я", "ти", "він", "вона", "воно", "ми", "ви", "вони", "а", "і", "та", "й", "але"}
REFL_HEAD_MARKERS = {"de": "sich", "nl": "zich", "sv": "sig", "es": "se", "ca": "se", "fr": "se", "it": "si", "pt": "se", "pl": "się"}

STRICT_FUNCTION_WORDS = {
    "en": {
        "a", "an", "the", "in", "on", "at", "by", "to", "of", "for", "as", "or", "and", "but",
        "if", "so", "no", "not", "up", "out", "off", "my", "me", "we", "us", "he", "it", "its",
        "his", "her", "our", "you", "they", "them", "this", "that", "these", "those", "who",
        "what", "which", "with", "from", "into", "over", "under", "about", "than", "then",
        "when", "where", "while", "after", "before", "one", "ones", "d", "m", "s", "t", "ve",
        "ll", "re",
    },
    "es": {
        "de", "la", "el", "los", "las", "un", "una", "unos", "unas", "y", "o", "ni", "en", "con",
        "sin", "por", "para", "sobre", "entre", "bajo", "hacia", "hasta", "desde", "ante",
        "tras", "como", "que", "se", "te", "me", "nos", "os", "lo", "le", "les", "mi", "tu",
        "su", "sus", "si", "no", "nada", "uno", "este", "esta", "estos", "estas", "ese", "esa",
        "eso",
    },
    "fr": {
        "le", "la", "les", "un", "une", "des", "de", "du", "au", "aux", "en", "dans", "sur",
        "sous", "par", "pour", "avec", "sans", "vers", "chez", "entre", "et", "ou", "ni",
        "mais", "car", "si", "que", "qui", "dont", "où", "ne", "pas", "je", "tu", "il", "elle",
        "on", "nous", "vous", "ils", "elles", "me", "te", "se", "lui", "leur", "y", "ce",
        "cet", "cette", "ces", "mon", "ton", "son", "ma", "ta", "sa", "mes", "tes", "ses",
        "notre", "votre", "nos", "vos",
    },
    "de": {
        "der", "die", "das", "den", "dem", "des", "ein", "eine", "einen", "einem", "einer",
        "eines", "und", "oder", "aber", "denn", "wenn", "weil", "dass", "ob", "als", "wie",
        "zu", "in", "an", "auf", "aus", "bei", "mit", "nach", "von", "vor", "für", "über",
        "unter", "durch", "gegen", "ohne", "um", "bis", "seit", "ich", "du", "er", "sie", "es",
        "wir", "ihr", "mich", "dich", "sich", "uns", "euch", "mir", "dir", "ihm", "ihnen",
        "mein", "meine", "dein", "deine", "sein", "seine", "ihr", "ihre", "unser", "euer",
        "nicht", "kein", "keine", "paar", "lang", "laut", "dank", "trotz", "nahe",
    },
    "it": {
        "il", "lo", "la", "i", "gli", "le", "un", "uno", "una", "di", "a", "da", "in", "con",
        "su", "per", "tra", "fra", "e", "o", "ma", "se", "che", "chi", "cui", "non", "mi",
        "ti", "si", "ci", "vi", "ne", "li", "mio", "tuo", "suo", "questo", "quello", "dove",
        "entro", "meno", "punto", "salvo",
    },
    "pt": {
        "o", "a", "os", "as", "um", "uma", "uns", "umas", "de", "do", "da", "dos", "das", "em",
        "no", "na", "nos", "nas", "por", "pelo", "pela", "para", "com", "sem", "sobre", "entre",
        "sob", "até", "desde", "após", "e", "ou", "mas", "nem", "se", "que", "quem", "como",
        "não", "me", "te", "lhe", "nos", "vos", "meu", "minha", "teu", "tua", "seu", "sua",
        "suas", "este", "esta", "esse", "essa", "isso", "isto", "nada", "caso",
    },
    "ca": {
        "el", "la", "els", "les", "un", "una", "uns", "unes", "de", "del", "dels", "a", "al",
        "als", "en", "amb", "sense", "per", "sobre", "entre", "sota", "cap", "i", "o", "ni",
        "però", "si", "que", "qui", "no", "em", "et", "es", "ens", "us", "me", "te", "se",
        "ho", "hi", "meu", "teu", "seu", "ses",
    },
    "nl": {
        "de", "het", "een", "in", "op", "aan", "bij", "met", "voor", "van", "uit", "naar",
        "door", "over", "onder", "tussen", "zonder", "tegen", "om", "tot", "te", "en", "of",
        "maar", "want", "dat", "als", "toen", "niet", "geen", "ik", "je", "jij", "hij", "zij",
        "ze", "wij", "we", "jullie", "me", "hem", "haar", "ons", "hun", "mijn", "jouw", "zijn",
        "meer", "min", "plus", "weer", "rond",
    },
    "sv": {
        "en", "ett", "den", "det", "de", "i", "på", "till", "av", "med", "för", "om", "från",
        "åt", "vid", "över", "under", "utan", "genom", "och", "eller", "men", "att", "som",
        "när", "inte", "jag", "du", "han", "hon", "vi", "ni", "mig", "dig", "sig", "oss", "er",
        "min", "din", "sin", "sitt",
    },
    "pl": {
        "w", "we", "z", "ze", "na", "do", "od", "po", "za", "o", "u", "przy", "przed", "pod",
        "nad", "przez", "bez", "dla", "i", "a", "ale", "lub", "albo", "czy", "że", "bo", "gdy",
        "jeśli", "jak", "nie", "się", "ja", "ty", "on", "ona", "ono", "my", "wy", "oni", "one",
        "ten", "ta", "to", "mój", "twój", "swój", "by", "je",
    },
    "ru": {
        "в", "во", "на", "с", "со", "к", "ко", "о", "об", "обо", "из", "изо", "от", "ото", "по",
        "за", "до", "у", "при", "для", "без", "под", "над", "перед", "через", "про", "и", "а",
        "но", "или", "да", "ни", "не", "что", "чтобы", "как", "если", "когда", "я", "ты", "он",
        "она", "оно", "мы", "вы", "они", "мой", "моя", "моё", "мою", "моем", "ими", "твой",
        "свой", "этот", "тот",
    },
    "uk": {
        "в", "у", "на", "з", "із", "зі", "до", "від", "по", "за", "про", "при", "для", "без",
        "під", "над", "перед", "через", "і", "й", "та", "а", "але", "або", "чи", "що", "щоб",
        "як", "коли", "якщо", "не", "ні", "я", "ти", "він", "вона", "воно", "ми", "ви", "вони",
        "мій", "твій", "свій", "цей", "той",
    },
}

IRREGULAR_CLOSED_OVERRIDES = {
    "en": {
        "am": ["be"], "is": ["be"], "are": ["be"], "was": ["be"], "were": ["be"], "been": ["be"], "being": ["be"],
        "has": ["have"], "had": ["have"], "having": ["have"],
        "does": ["do"], "did": ["do"], "done": ["do"],
        "given": ["given", "give"], "gone": ["gone", "go"], "said": ["said", "say"], "came": ["came", "come"],
        "couldn't": ["couldn't", "can't", "cannot"],
    },
    "de": {
        "bin": ["sein"], "bist": ["sein"], "ist": ["sein"], "sind": ["sein"], "seid": ["sein"],
        "war": ["sein"], "warst": ["sein"], "waren": ["sein"], "wart": ["sein"], "gewesen": ["sein"],
        "wäre": ["sein"], "wären": ["sein"], "sei": ["sein"], "seien": ["sein"],
        "habe": ["haben"], "hast": ["haben"], "hat": ["haben"], "hatte": ["haben"], "hattest": ["haben"],
        "hatten": ["haben"], "hattet": ["haben"], "gehabt": ["haben"], "hätte": ["haben"], "hätten": ["haben"],
        "werde": ["werden"], "wirst": ["werden"], "wird": ["werden"], "wurde": ["werden"],
        "wurden": ["werden"], "geworden": ["werden"], "würde": ["werden"], "würden": ["werden"],
    },
    "uk": {
        "є": ["бути"], "був": ["бути"], "була": ["бути"], "було": ["бути"], "були": ["бути"],
        "буду": ["бути"], "будеш": ["бути"], "буде": ["бути"], "будемо": ["бути"], "будете": ["бути"], "будуть": ["бути"],
        "узяв": ["взяти"], "узяла": ["взяти"], "узяли": ["взяти"], "узяти": ["взяти"],
        "дійшов": ["дійти"], "дійшла": ["дійти"], "дійшли": ["дійти"],
        "маю": ["мати"], "маєш": ["мати"], "має": ["мати"], "маємо": ["мати"], "маєте": ["мати"], "мають": ["мати"],
        "почав": ["почати"], "іде": ["іти", "йти"],
    },
    "nl": {
        "ben": ["zijn"], "bent": ["zijn"], "is": ["zijn"], "was": ["zijn"], "waren": ["zijn"], "geweest": ["zijn"],
        "heb": ["hebben"], "hebt": ["hebben"], "heeft": ["hebben"], "had": ["hebben"], "hadden": ["hebben"], "gehad": ["hebben"],
        "doe": ["doen"], "gezien": ["zien"], "zat": ["zitten"],
    },
    "sv": {
        "är": ["vara"], "var": ["vara"], "varit": ["vara"], "har": ["ha"], "hade": ["ha"], "haft": ["ha"],
    },
    "es": {
        "soy": ["ser"], "eres": ["ser"], "es": ["ser"], "somos": ["ser"], "son": ["ser"],
        "fui": ["ser", "ir"], "fuiste": ["ser", "ir"], "fue": ["ser", "ir"], "fuimos": ["ser", "ir"],
        "fueron": ["ser", "ir"], "fuera": ["ser", "ir"], "fuese": ["ser", "ir"],
        "estoy": ["estar"], "estás": ["estar"], "está": ["estar"], "están": ["estar"],
        "estaba": ["estar"], "estuvo": ["estar"], "esté": ["estar"],
        "dé": ["dar"], "dés": ["dar"], "sé": ["saber", "ser"],
        "hace": ["hacer"], "dado": ["dar"], "dicho": ["decir"],
    },
    "fr": {
        "suis": ["être"], "es": ["être"], "est": ["être"], "sommes": ["être"], "sont": ["être"],
        "étais": ["être"], "était": ["être"], "été": ["être"], "soit": ["être"],
        "a": ["a", "avoir"], "ai": ["avoir"], "as": ["avoir"], "avons": ["avoir"], "ont": ["avoir"],
        "avait": ["avoir"], "eu": ["avoir"],
        "allé": ["aller"], "allée": ["aller"], "allés": ["aller"], "allées": ["aller"],
        "passé": ["passer"], "né": ["naître"], "vu": ["voir"], "su": ["savoir"], "puis": ["pouvoir"],
    },
    "it": {
        "sono": ["essere"], "sei": ["essere"], "è": ["essere"], "siamo": ["essere"], "era": ["essere"],
        "stato": ["essere"], "sia": ["essere"],
        "ho": ["avere"], "hai": ["avere"], "ha": ["avere"], "abbiamo": ["avere"], "hanno": ["avere"],
        "aveva": ["avere"], "avuto": ["avere"],
        "sta": ["stare"], "sto": ["stare"], "so": ["sapere"], "scritto": ["scrivere"], "dà": ["dare"],
    },
    "pt": {
        "sou": ["ser"], "és": ["ser"], "é": ["ser"], "somos": ["ser"], "são": ["ser"],
        "fui": ["ser", "ir"], "foi": ["ser", "ir"], "foram": ["ser", "ir"],
        "fora": ["ser", "ir"], "fosse": ["ser", "ir"],
        "estou": ["estar"], "estás": ["estar"], "está": ["estar"], "estão": ["estar"],
        "estava": ["estar"], "esteve": ["estar"],
        "dá": ["dar"], "dado": ["dar"], "dada": ["dar"], "feito": ["fazer"], "feita": ["fazer"],
    },
    "ca": {
        "sóc": ["ser"], "ets": ["ser"], "és": ["ser"], "som": ["ser"], "són": ["ser"], "era": ["ser"],
        "sia": ["ser"], "va": ["anar"], "fa": ["fer"], "té": ["tenir"], "mort": ["morir"], "escrit": ["escriure"],
    },
    "ru": {
        "был": ["быть"], "была": ["быть"], "было": ["быть"], "были": ["быть"], "есть": ["быть"],
        "дай": ["дать"], "давай": ["давать"], "давайте": ["давать"],
    },
    "pl": {
        "jest": ["być"], "są": ["być"], "był": ["być"], "była": ["być"], "było": ["być"],
        "byli": ["być"], "były": ["być"], "bądź": ["być"],
        "ma": ["mieć"], "może": ["móc"], "musi": ["musieć"],
    },
}

TIER_PRIORITY = {
    "idiomatic": 5, "functional": 4, "phrasal_verb": 3, "separable_verb": 3,
    "reflexive_verb": 3, "corpus_lemmatized": 2, "llm_core": 3, "other_phrase": 1,
}

ASPECT_TAG_RE = re.compile(r"\s+(?:pf|impf)\b.*$", re.IGNORECASE)


def norm_text(text: str) -> str:
    d = unicodedata.normalize("NFD", text.replace("İ", "i"))
    out: list[str] = []
    last_base = ""
    for ch in d:
        if ch == "\u0301" and last_base and "\u0400" <= last_base <= "\u04ff":
            continue
        if not unicodedata.combining(ch):
            last_base = ch
        out.append(ch)
    return unicodedata.normalize("NFC", "".join(out)).replace("\u2019", "'").replace("\u2018", "'").lower().strip()


def norm_sent(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text).lower()).strip()


def tokenize_words(text: str, allow_ellipsis: bool = False) -> list[str]:
    normed = norm_text(text)
    if allow_ellipsis:
        normed = normed.replace("...", " \u2026 ")
    out = []
    for m in SURFACE_RE.finditer(normed):
        form = m.group(0)
        if allow_ellipsis and form == "\u2026":
            out.append("\u2026")
            continue
        if not WORD_CHAR_RE.search(form) or HAS_DIGIT_RE.search(form):
            if HAS_DIGIT_RE.search(form):
                return []
            continue
        out.append(form)
    return out


def clean_form_str(raw: str) -> str:
    return FORM_PREFIX_RE.sub("", raw).strip()


def is_affix_or_abbrev(raw_word: str) -> bool:
    s = raw_word.strip()
    if not s or s.startswith("-") or s.endswith("-"):
        return True
    if len(s) <= 3 and s.isupper() and s.isalpha():
        return True
    return False


def is_de_perfect_infinitive(toks: list[str]) -> bool:
    if len(toks) != 2:
        return False
    p, aux = toks
    return aux in ("haben", "sein") and p.startswith("ge") and len(p) >= 5 and (p.endswith("t") or p.endswith("en"))


NOMINAL_LOCUTION_CATS = (
    "locution nominale", "locutions nominales", "locución nominal",
    "locuzione nominale", "locuzioni nominali",
)


def _has_idiom_cat(cats: list[str]) -> bool:
    for c in cats:
        if any(nom in c for nom in NOMINAL_LOCUTION_CATS):
            continue
        if any(k in c for k in ("idiom", "set phrase", "figurative", "redewendung", "fixed", "locution", "locución", "locuzione", "fraseolog")):
            return True
    return False


def sense_flags(senses: list[dict], top_cats: list[str]) -> tuple[bool, bool, float, bool, bool, bool]:
    if not senses:
        return False, False, 0.0, False, False, False
    all_form_of = True
    all_stale = True
    idiom_senses = 0
    has_noun_keep = False
    any_refl = False
    non_stale_count = 0
    non_stale_refl = 0
    cat_idiom = _has_idiom_cat(top_cats)
    cat_noun_keep = cat_idiom or any(any(k in c for k in ("colloquial", "slang", "wortverbindung")) for c in top_cats)
    cat_refl = any("reflexiv" in c or "pronominal" in c for c in top_cats)
    for s in senses:
        tags = {str(t).lower() for t in s.get("tags", []) or []}
        raw_tags = {str(t).lower() for t in s.get("raw_tags", []) or []}
        all_tags = tags | raw_tags
        cats = [str(c.get("name", "") if isinstance(c, dict) else c).lower() for c in s.get("categories", []) or []]
        is_fo = bool(s.get("form_of") or "form-of" in tags)
        is_st = bool(tags & STALE_SENSE_TAGS)
        if not is_fo:
            all_form_of = False
        if not is_st:
            all_stale = False
            non_stale_count += 1
        if (all_tags & IDIOM_TAGS) or _has_idiom_cat(cats):
            idiom_senses += 1
        if (all_tags & NOUN_KEEP_TAGS) or any(k in c for c in cats for k in ("idiom", "redewendung", "colloquial", "slang")):
            has_noun_keep = True
        s_refl = ("reflexive" in all_tags or "reflexiv" in all_tags or "pronominal" in all_tags or any("reflexiv" in c or "pronominal" in c for c in cats))
        if s_refl:
            any_refl = True
            if not is_st:
                non_stale_refl += 1
    ratio = (idiom_senses / len(senses)) if senses else 0.0
    if cat_idiom and ratio == 0.0:
        ratio = 0.75
    all_refl = (non_stale_count > 0 and non_stale_refl == non_stale_count)
    return all_form_of, all_stale, round(ratio, 3), (has_noun_keep or cat_noun_keep), (any_refl or cat_refl), all_refl


def load_exclusion_set(books_dir: Path | None = None) -> set[str]:
    excl: set[str] = set()
    for dp in (EVAL_DIR, EVAL_DIR.parent / "eval-prelabelled"):
        if not dp.is_dir():
            continue
        for p in dp.glob("*.json"):
            d = json.loads(p.read_text(encoding="utf-8"))
            for split in ("val", "test"):
                for row in d.get(split, []):
                    txt = row.get("text") or " ".join(t["form"] for t in row.get("tokens", []))
                    if txt:
                        excl.add(norm_sent(txt))
    if books_dir is not None and books_dir.is_dir():
        for p in books_dir.glob("*.json"):
            for row in json.loads(p.read_text(encoding="utf-8")):
                excl.add(norm_sent(row["text"]))
    return excl


def is_en_basic_motion(tokens: list[str], lemmas: dict[str, list[str]]) -> bool:
    if len(tokens) != 2:
        return False
    return any(v in EN_BASIC_MOTION_VERBS for v in lemmas.get(tokens[0], [tokens[0]])) and tokens[1] in EN_BASIC_MOTION_PREPS


def compile_en_slot_template(tokens: list[str]) -> list[str] | None:
    m = list(tokens)
    if len(m) >= 3 and m[0] == "to":
        m.pop(0)
    slots = OPEN_SLOT_WORDS["en"]
    while m and m[0] in slots:
        m.pop(0)
    while m and m[-1] in slots:
        m.pop()
    if len(m) < 2 or len(m) > 6:
        return None
    has_slot = False
    out: list[str] = []
    for t in m:
        if t in POSS_WORDS:
            out.append("POSS"); has_slot = True
        elif t in REFL_WORDS:
            out.append("REFL"); has_slot = True
        elif t in slots:
            if not out or out[-1] != "GAP":
                out.append("GAP"); has_slot = True
        else:
            out.append(t)
    while out and out[0] == "GAP":
        out.pop(0)
    while out and out[-1] == "GAP":
        out.pop()
    lit_count = sum(1 for x in out if x not in ("POSS", "REFL", "GAP"))
    return out if (has_slot and lit_count >= 2 and len(out) <= 6) else None


def stream_kaikki_entries(path: Path, filter_lang_code: str | None = None):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if filter_lang_code is not None and obj.get("lang_code") != filter_lang_code:
                continue
            yield obj


def lemmatize_seq(tokens: list[str], lemmas: dict[str, list[str]]) -> list[str]:
    out = []
    for t in tokens:
        ls = lemmas.get(t)
        out.append(ls[0] if (ls and t not in ls) else t)
    return out


def collect_active_vocab(lang: str, lex: dict) -> set[str]:
    vocab: set[str] = set()
    for e in lex.get("contiguous", []):
        vocab.update(str(t) for t in e.get("tokens", []))
    for e in lex.get("flex_frames", []):
        vocab.update(str(t) for t in e.get("tokens", []))
    for e in lex.get("separable_frames", []):
        if e.get("verb_lemma"):
            vocab.add(str(e["verb_lemma"]))
        if e.get("particle"):
            vocab.add(str(e["particle"]))
    for e in lex.get("slot_templates", []):
        for t in e.get("pattern", []):
            if t not in ("POSS", "REFL", "GAP"):
                vocab.add(str(t))
    for e in lex.get("reflexive_frames", []):
        if e.get("verb_lemma"):
            vocab.add(str(e["verb_lemma"]))
    for key, group in ALLOMORPHS_BY_LANG.get(lang, {}).items():
        if key in vocab or any(g in vocab for g in group):
            vocab.update(group)
    return vocab


def compile_language(lang: str, excl: set[str]) -> dict:
    t0 = time.perf_counter()
    closed_class_words: set[str] = set()
    lemmas_raw: defaultdict[str, set[str]] = defaultdict(set)
    verb_lemmas_raw: defaultdict[str, set[str]] = defaultdict(set)
    contiguous_map: dict[tuple[str, ...], dict] = {}
    separable_map: dict[tuple[str, str], dict] = {}
    slot_map: dict[tuple[str, ...], dict] = {}
    refl_verbs: dict[str, dict] = {}
    refl_sep_verbs: set[tuple[str, str]] = set()
    flex_frame_map: dict[tuple[str, ...], dict] = {}

    sep_prefix_candidates: dict[str, list[tuple[str, str, str, bool, float]]] = defaultdict(list)
    sep_prefix_bases: defaultdict[str, set[str]] = defaultdict(set)
    stats = Counter()
    open_slots = OPEN_SLOT_WORDS.get(lang, set())
    refl_marker = REFL_HEAD_MARKERS.get(lang)
    refl_set = REFL_TOKENS_BY_LANG.get(lang, set())

    def add_contiguous(toks: list[str], tier: str, source: str, idiom_ratio: float, canonical: str | None = None) -> None:
        key = tuple(toks)
        prev = contiguous_map.get(key)
        cand = {
            "tokens": toks, "tier": tier, "source": source,
            "canonical": canonical or " ".join(toks), "idiom_ratio": round(idiom_ratio, 3),
        }
        if prev is None:
            contiguous_map[key] = cand
        else:
            best_ratio = max(prev["idiom_ratio"], idiom_ratio)
            if TIER_PRIORITY.get(tier, 0) > TIER_PRIORITY.get(prev["tier"], 0) or (
                source.startswith("kaikki") and not prev["source"].startswith("kaikki")
            ):
                cand["idiom_ratio"] = best_ratio
                contiguous_map[key] = cand
            else:
                prev["idiom_ratio"] = best_ratio

    sources: list[tuple[Path, str | None, str]] = []
    en_p = KAIKKI_DIR / f"{lang}.jsonl.gz"
    if en_p.is_file():
        sources.append((en_p, None, "kaikki_enwikt"))
    if lang in NATIVE_DUMP_LANGS:
        nat_p = KAIKKI_DIR / f"{lang}-native.jsonl.gz"
        if nat_p.is_file():
            sources.append((nat_p, lang, "kaikki_native"))

    for kpath, lcode, src_name in sources:
        for obj in stream_kaikki_entries(kpath, filter_lang_code=lcode):
            stats[f"lines_{src_name}"] += 1
            raw_word = str(obj.get("word", "")).strip()
            if not raw_word or is_affix_or_abbrev(raw_word):
                continue
            pos = str(obj.get("pos", "")).lower()
            senses = obj.get("senses", []) or []
            top_cats = [str(c.get("name", "") if isinstance(c, dict) else c).lower() for c in obj.get("categories", []) or []]
            all_form_of, all_stale, idiom_ratio, has_noun_keep, _any_refl, all_refl = sense_flags(senses, top_cats)

            raw_toks = tokenize_words(raw_word)
            if not raw_toks:
                continue

            if len(raw_toks) == 1:
                wn = raw_toks[0]
                if pos in CLOSED_CLASS_POS:
                    if not all_stale:
                        closed_class_words.add(wn)
                    continue
                if pos not in OPEN_CLASS_POS:
                    continue
                if not all_form_of:
                    lemmas_raw[wn].add(wn)
                for s in senses:
                    for fo in s.get("form_of", []) or []:
                        target = ASPECT_TAG_RE.sub("", str(fo.get("word", "")).strip()).strip()
                        if not target or is_affix_or_abbrev(target):
                            continue
                        tt = tokenize_words(target)
                        if len(tt) == 1:
                            lemmas_raw[wn].add(tt[0])
                            if pos == "verb":
                                verb_lemmas_raw[wn].add(tt[0])
                for fm in obj.get("forms", []) or []:
                    ftags = {str(t).lower() for t in fm.get("tags", []) or []}
                    if ftags & SKIP_FORM_TAGS:
                        continue
                    fstr = clean_form_str(str(fm.get("form", "")))
                    if not fstr or fstr == "-" or is_affix_or_abbrev(fstr):
                        continue
                    ftoks = tokenize_words(fstr)
                    if len(ftoks) == 1:
                        if not all_form_of:
                            lemmas_raw[ftoks[0]].add(wn)
                            if pos == "verb":
                                verb_lemmas_raw[ftoks[0]].add(wn)
                    elif lang in ("de", "nl") and pos == "verb" and len(ftoks) == 2 and not all_form_of and not all_stale:
                        vform, part = ftoks
                        if wn.startswith(part) and len(wn) > len(part) + 2 and part.isalpha() and vform.isalpha():
                            base_verb = wn[len(part):]
                            sep_prefix_candidates[part].append((base_verb, vform, wn, all_refl, idiom_ratio))
                            sep_prefix_bases[part].add(wn)
                if lang in ("de", "nl", "sv") and pos == "verb" and all_refl and not all_form_of and not all_stale:
                    if wn not in refl_verbs:
                        refl_verbs[wn] = {
                            "verb_lemma": wn, "canonical": f"{refl_marker} {wn}",
                            "tier": "reflexive_verb", "source": src_name, "idiom_ratio": max(idiom_ratio, 0.5),
                        }
                        stats["oblig_refl"] += 1
                continue

            if all_form_of or all_stale or pos in SKIP_MWE_POS:
                continue
            if _is_hard_bad_entry(senses, top_cats, pos) or _is_bad_tokens(raw_toks):
                continue
            if lang == "fr" and src_name == "kaikki_native" and _is_fr_taxon_nominal(senses, top_cats, pos):
                continue
            is_nominal_locution = any(nom in c for c in top_cats for nom in NOMINAL_LOCUTION_CATS)
            is_native_idiom = (
                src_name == "kaikki_native"
                and not is_nominal_locution
                and (_has_idiom_cat(top_cats) or any("zwrot" in c for c in top_cats))
            )
            if pos == "noun":
                if not (has_noun_keep or is_native_idiom or (src_name == "kaikki_native" and is_nominal_locution)):
                    continue
            elif pos not in KEEP_MWE_POS and not is_native_idiom:
                continue

            if lang == "de" and is_de_perfect_infinitive(raw_toks):
                continue

            if lang == "en" and any(t in (POSS_WORDS | REFL_WORDS | open_slots) for t in raw_toks):
                tmpl = compile_en_slot_template(raw_toks)
                if tmpl is not None:
                    tkey = tuple(tmpl)
                    if tkey not in slot_map:
                        slot_map[tkey] = {
                            "pattern": tmpl,
                            "tier": "idiomatic" if idiom_ratio > 0 else ("phrasal_verb" if pos == "verb" else "other_phrase"),
                            "source": src_name, "canonical": " ".join(raw_toks), "idiom_ratio": idiom_ratio,
                        }
                continue

            m_toks = list(raw_toks)
            if lang == "en" and pos == "verb" and len(m_toks) >= 3 and m_toks[0] == "to":
                m_toks.pop(0)
            while m_toks and m_toks[0] in open_slots:
                m_toks.pop(0)
            while m_toks and m_toks[-1] in open_slots:
                m_toks.pop()

            # Dedicated reflexive headwords ("sich X", "se X", "zich X", "X się")
            if refl_marker and len(m_toks) == 2 and pos in ("verb", "phrase"):
                if m_toks[0] == refl_marker:
                    v_lem = m_toks[1]
                    if v_lem not in refl_verbs:
                        refl_verbs[v_lem] = {"verb_lemma": v_lem, "canonical": f"{refl_marker} {v_lem}", "tier": "reflexive_verb", "source": src_name, "idiom_ratio": max(idiom_ratio, 0.7)}
                        stats["headword_refl"] += 1
                    continue
                if lang in ("pl", "sv") and m_toks[1] == refl_marker:
                    v_lem = m_toks[0]
                    if v_lem not in refl_verbs:
                        refl_verbs[v_lem] = {"verb_lemma": v_lem, "canonical": f"{v_lem} {refl_marker}", "tier": "reflexive_verb", "source": src_name, "idiom_ratio": max(idiom_ratio, 0.7)}
                        stats["headword_refl"] += 1
                    continue

            if len(m_toks) < 2 or len(m_toks) > 6 or any(t in open_slots for t in m_toks):
                continue
            if lang == "uk" and idiom_ratio == 0.0 and pos not in FUNCTIONAL_POS and m_toks[0] in UK_NOISE_HEADS:
                continue

            if idiom_ratio > 0.0 or is_native_idiom:
                tier = "idiomatic"
                ratio_val = idiom_ratio if not is_native_idiom else max(idiom_ratio, 0.8)
            elif pos in FUNCTIONAL_POS:
                tier = "functional"
                ratio_val = idiom_ratio
            elif lang in ("en", "sv") and pos == "verb":
                tier = "phrasal_verb"
                ratio_val = idiom_ratio
            else:
                tier = "other_phrase"
                ratio_val = 0.0
            add_contiguous(m_toks, tier, src_name, ratio_val, " ".join(m_toks))

            if lang == "en" and pos == "verb" and len(m_toks) == 2 and m_toks[1] in EN_PARTICLES:
                skey = (m_toks[0], m_toks[1])
                if skey not in separable_map:
                    separable_map[skey] = {"verb_lemma": m_toks[0], "particle": m_toks[1], "max_gap": 4, "tier": "phrasal_verb", "source": src_name, "canonical": " ".join(m_toks), "idiom_ratio": idiom_ratio}
            elif lang == "sv" and pos == "verb" and len(m_toks) == 2 and m_toks[1] in SV_PARTICLES:
                skey = (m_toks[0], m_toks[1])
                if skey not in separable_map:
                    separable_map[skey] = {"verb_lemma": m_toks[0], "particle": m_toks[1], "max_gap": 4, "tier": "separable_verb", "source": src_name, "canonical": " ".join(m_toks), "idiom_ratio": idiom_ratio}

    if lang == "en":
        for ph in ("come to", "live up to", "look forward to", "get back to", "own up to", "point of view"):
            toks = ph.split()
            if tuple(toks) not in contiguous_map:
                add_contiguous(toks, "idiomatic", "kaikki_enwikt", 0.7, ph)
        extra_slot_patterns = (
            ["take", "GAP", "for", "granted"],
            ["take", "GAP", "into", "account"],
            ["keep", "GAP", "in", "mind"],
            ["bear", "GAP", "in", "mind"],
            ["bring", "GAP", "to", "mind"],
            ["bring", "GAP", "to", "light"],
            ["put", "GAP", "at", "ease"],
            ["take", "GAP", "by", "surprise"],
            ["catch", "GAP", "off", "guard"],
            ["leave", "GAP", "in", "the", "dark"],
        )
        for pat in extra_slot_patterns:
            tkey = tuple(pat)
            if tkey not in slot_map:
                canon = " ".join("..." if x == "GAP" else x for x in pat)
                slot_map[tkey] = {
                    "pattern": pat,
                    "tier": "idiomatic",
                    "source": "kaikki_enwikt",
                    "canonical": canon,
                    "idiom_ratio": 0.9,
                }

    if lang in ("de", "nl"):
        stop_p = {"ich", "du", "er", "sie", "es", "wir", "ihr", "man", "sich", "nicht", "der", "die", "das", "ein", "eine", "und", "oder", "ist", "hat", "ik", "je", "hij", "zij", "we", "het", "de", "een", "en", "niet"}
        valid_prefixes = {p for p, verbs in sep_prefix_bases.items() if len(verbs) >= 2 and p not in stop_p}
        if lang == "de":
            valid_prefixes.add("zu")
        for part in valid_prefixes:
            for base_verb, vform, wn, is_refl, idiom_ratio in sep_prefix_candidates[part]:
                lemmas_raw[vform].add(base_verb)
                skey = (base_verb, part)
                if skey not in separable_map:
                    separable_map[skey] = {"verb_lemma": base_verb, "particle": part, "max_gap": 10, "tier": "separable_verb", "source": "kaikki_merged", "canonical": wn, "idiom_ratio": idiom_ratio}
                if is_refl:
                    refl_sep_verbs.add(skey)

    # Clean lemma table with strict function-word protection (homograph verbs keep verb lemmas).
    strict_func = STRICT_FUNCTION_WORDS.get(lang, set())
    lemmas_clean: dict[str, list[str]] = {}
    for surf, lset in sorted(lemmas_raw.items()):
        if surf in closed_class_words:
            continue
        cleaned = sorted(lset)
        if surf in cleaned:
            cleaned.remove(surf)
            cleaned.insert(0, surf)
        lemmas_clean[surf] = cleaned
    for cw in closed_class_words:
        v_lems = sorted(verb_lemmas_raw.get(cw, set()) - {cw})
        if cw not in strict_func and v_lems:
            lemmas_clean[cw] = [cw] + v_lems
        else:
            lemmas_clean[cw] = [cw]
    for surf, override in IRREGULAR_CLOSED_OVERRIDES.get(lang, {}).items():
        lemmas_clean[norm_text(surf)] = [norm_text(v) for v in override]

    # Strict corpus_lemmatized mining from zero-leakage v4-train.jsonl
    seen_sids: set[str] = set()
    c_counts: Counter[tuple[str, ...]] = Counter()
    c_sonnet: Counter[tuple[str, ...]] = Counter()
    c_cap_noninit: Counter[tuple[str, ...]] = Counter()
    d_counts: Counter[tuple[str, ...]] = Counter()
    d_sonnet: Counter[tuple[str, ...]] = Counter()
    corpus_refl_counts: Counter[str] = Counter()

    with TRAIN_JSONL.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("lang") != lang:
                continue
            sid = str(row["id"])
            if sid in seen_sids:
                continue
            seen_sids.add(sid)
            if norm_sent(" ".join(row["tokens"])) in excl:
                continue
            tmap_raw = {int(tid): str(form) for tid, form in zip(row["token_ids"], row["tokens"])}
            tmap = {tid: norm_text(fm) for tid, fm in tmap_raw.items()}
            is_sonnet = row.get("source_kind") == "sonnet_v4_book"
            for p in row.get("fixed_phrases", []):
                if p.get("type") == "name":
                    continue
                tids = sorted(int(x) for x in p.get("tokens", []) if int(x) in tmap)
                if len(tids) < 2 or len(tids) > 5:
                    continue
                forms = [tmap[tid] for tid in tids]
                raw_forms = [tmap_raw[tid] for tid in tids]
                if any(not WORD_CHAR_RE.search(w) or HAS_DIGIT_RE.search(w) for w in forms):
                    continue
                lems = tuple(lemmatize_seq(forms, lemmas_clean))
                if refl_set and p.get("type") == "reflexive" and len(lems) == 2:
                    if lems[0] in refl_set:
                        corpus_refl_counts[lems[1]] += 1
                    elif lems[1] in refl_set:
                        corpus_refl_counts[lems[0]] += 1
                is_c = (tids == list(range(tids[0], tids[0] + len(tids))))
                if is_c:
                    c_counts[lems] += 1
                    if is_sonnet:
                        c_sonnet[lems] += 1
                    if any(rf[:1].isupper() and rf[1:].islower() for rf in raw_forms[1:]):
                        c_cap_noninit[lems] += 1
                elif len(lems) in (2, 3):
                    d_counts[lems] += 1
                    if is_sonnet:
                        d_sonnet[lems] += 1

    hanging = HANGING_ARTICLES.get(lang, set())
    for lems, cnt in c_counts.most_common():
        is_en_xofy = (lang == "en" and len(lems) == 3 and lems[1] == "of" and cnt >= 2)
        if not (cnt >= 3 or c_sonnet[lems] >= 2 or is_en_xofy):
            continue
        if lems[-1] in hanging:
            continue
        if c_cap_noninit[lems] / cnt > 0.50 and lang != "de":
            continue
        if lang == "uk" and lems in UK_PARL_BOILERPLATE:
            continue
        if lang == "de" and is_de_perfect_infinitive(list(lems)):
            continue
        if lems not in contiguous_map:
            add_contiguous(list(lems), "corpus_lemmatized", "corpus_lemmatized", 0.55, " ".join(lems))
            stats["added_corpus_contig"] += 1

    for lems, cnt in d_counts.most_common():
        if not (cnt >= 3 or d_sonnet[lems] >= 2):
            continue
        if lems[-1] in hanging:
            continue
        if refl_set and len(lems) == 2 and (lems[0] in refl_set or lems[1] in refl_set):
            continue
        if lems not in flex_frame_map:
            flex_frame_map[lems] = {
                "tokens": list(lems), "max_gap": 5 if lang in ("de", "nl") else 4,
                "tier": "corpus_lemmatized", "source": "corpus_lemmatized",
                "canonical": " \u2026 ".join(lems), "idiom_ratio": 0.55,
            }
            stats["added_corpus_disc"] += 1

    if refl_marker:
        for v_lem, cnt in corpus_refl_counts.items():
            if cnt >= 3 and v_lem not in refl_verbs:
                refl_verbs[v_lem] = {"verb_lemma": v_lem, "canonical": f"{refl_marker} {v_lem}", "tier": "reflexive_verb", "source": "corpus_lemmatized", "idiom_ratio": 0.6}
                stats["corpus_refl"] += 1

    # Merge llm_core_{de,uk,ca,sv}.json (supports both {entries:[{phrase,tier}]} and [{canonical,kind}])
    llm_path = OUT_DIR / f"llm_core_{lang}.json"
    if llm_path.is_file():
        raw_llm = json.loads(llm_path.read_text(encoding="utf-8"))
        entries = raw_llm.get("entries", []) if isinstance(raw_llm, dict) else raw_llm
        for item in entries:
            raw_ph = str(item.get("phrase") or item.get("canonical") or "").strip()
            tier = str(item.get("tier") or item.get("kind") or "idiomatic")
            if not raw_ph:
                continue
            if item.get("verb_lemma") and item.get("particle") and lang in ("sv", "nl", "de"):
                vl, pt = norm_text(str(item["verb_lemma"])), norm_text(str(item["particle"]))
                skey = (vl, pt)
                if skey not in separable_map:
                    separable_map[skey] = {"verb_lemma": vl, "particle": pt, "max_gap": 4 if lang == "sv" else 10, "tier": "separable_verb", "source": "llm_core", "canonical": raw_ph, "idiom_ratio": 0.8}
            has_gap = ("…" in raw_ph) or ("..." in raw_ph)
            toks = tokenize_words(raw_ph, allow_ellipsis=True)
            if not toks:
                continue
            if has_gap:
                ct = [t for t in toks if t != "\u2026"]
                if 2 <= len(ct) <= 4:
                    lems = tuple(lemmatize_seq(ct, lemmas_clean))
                    if lems not in flex_frame_map:
                        flex_frame_map[lems] = {"tokens": list(lems), "max_gap": 4, "tier": tier, "source": "llm_core", "canonical": raw_ph, "idiom_ratio": 0.8 if tier == "idiomatic" else 0.3}
                continue
            if len(toks) < 2 or len(toks) > 6:
                continue
            lems = lemmatize_seq(toks, lemmas_clean)
            if refl_marker and len(lems) == 2 and (lems[0] == refl_marker or (lang in ("pl", "sv") and lems[1] == refl_marker)):
                v_lem = lems[1] if lems[0] == refl_marker else lems[0]
                if v_lem not in refl_verbs:
                    refl_verbs[v_lem] = {"verb_lemma": v_lem, "canonical": raw_ph, "tier": "reflexive_verb", "source": "llm_core", "idiom_ratio": 0.7}
                continue
            add_contiguous(lems, tier, "llm_core", 0.8 if tier == "idiomatic" else 0.4, raw_ph)
            if lang == "sv" and len(lems) == 2 and lems[1] in SV_PARTICLES and tuple(lems) not in separable_map:
                separable_map[tuple(lems)] = {"verb_lemma": lems[0], "particle": lems[1], "max_gap": 4, "tier": "separable_verb", "source": "llm_core", "canonical": raw_ph, "idiom_ratio": 0.8}
            if lang in ("uk", "de", "nl", "ru", "pl") and len(lems) in (2, 3) and tier in ("idiomatic", "other_phrase"):
                fkey = tuple(lems)
                if fkey not in flex_frame_map:
                    flex_frame_map[fkey] = {"tokens": list(lems), "max_gap": 3 if len(lems) == 2 else 4, "tier": tier, "source": "llm_core", "canonical": raw_ph, "idiom_ratio": 0.7 if tier == "idiomatic" else 0.3}

    if lang == "uk" and ("покінчити", "з", "собою") not in contiguous_map:
        add_contiguous(["покінчити", "з", "собою"], "idiomatic", "llm_core", 0.9, "покінчити з собою")

    contig_list = list(contiguous_map.values())
    for e in contig_list:
        e["is_basic_motion"] = is_en_basic_motion(e["tokens"], lemmas_clean) if lang == "en" else False
    sep_list = list(separable_map.values())
    for e in sep_list:
        e["is_basic_motion"] = is_en_basic_motion([e["verb_lemma"], e["particle"]], lemmas_clean) if lang == "en" else False
        e["is_refl_sep"] = (lang in ("de", "nl") and (e["verb_lemma"], e["particle"]) in refl_sep_verbs)

    lex_payload = {
        "lang": lang,
        "contiguous": contig_list,
        "separable_frames": sep_list,
        "slot_templates": list(slot_map.values()),
        "reflexive_frames": list(refl_verbs.values()),
        "flex_frames": list(flex_frame_map.values()),
    }

    # Automatically prune lemma table strictly to lexicon-active surface forms!
    active_vocab = collect_active_vocab(lang, lex_payload)
    pruned_lemmas: dict[str, list[str]] = {}
    uk_blocks = 0
    for surf, lems in lemmas_clean.items():
        kept = [l for l in lems if l in active_vocab]
        if kept and kept != [surf]:
            pruned_lemmas[surf] = kept
        elif not kept and lang == "uk":
            fb = uk_regular_verb_fallback(surf)
            if fb and (set(fb) & active_vocab):
                pruned_lemmas[surf] = [surf]
                uk_blocks += 1

    PRUNED_DIR.mkdir(parents=True, exist_ok=True)
    lex_bytes = json.dumps(lex_payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    lem_bytes = json.dumps(pruned_lemmas, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    (PRUNED_DIR / f"lexicon_{lang}.json").write_bytes(lex_bytes)
    (PRUNED_DIR / f"lemmas_{lang}.json").write_bytes(lem_bytes)

    lex_gz = len(gzip.compress(lex_bytes, compresslevel=9)) / (1024 * 1024)
    lem_gz = len(gzip.compress(lem_bytes, compresslevel=9)) / (1024 * 1024)

    # Measure gold recall & latency via Stage1Matcher12
    eval_name = {"en": "en_teacher", "pt": "pt_teacher", "nl": "nl_teacher"}.get(lang, lang)
    ep = EVAL_DIR.parent / "eval-prelabelled" / f"{eval_name}.json"
    if not ep.is_file():
        ep = EVAL_DIR / f"{eval_name}.json"
    import tempfile
    _sl = compile_language_slice(lang, lex_payload, pruned_lemmas, set(), set(), FLEX_REVERSIBLE_LANGS)
    with tempfile.NamedTemporaryFile(suffix=".bin") as _tf:
        write_mwe1_bundle(Path(_tf.name), {lang: _sl})
        matcher = BinaryStage1Matcher(lang, Mwe1Reader(Path(_tf.name)).slice_for(lang))
    raw = json.loads(ep.read_text(encoding="utf-8"))
    rows = list(raw.get("val", [])) + list(raw.get("test", []))
    gtot = hit_g = raw_tot = 0
    t_m0 = time.perf_counter()
    for r in rows:
        td = r["tokens"]
        ts = {int(t["id"]) for t in td}
        golds = (
            {tuple(sorted(int(x) for x in mw["tokenIds"] if int(x) in ts)) for mw in r["mwes"]}
            if "mwes" in r
            else {tuple(sorted(int(x) for x in ph["tokens"] if int(x) in ts)) for ph in r.get("phrases", []) if ph.get("type") != "name"}
        )
        golds = {g for g in golds if len(g) >= 2}
        preds = {tuple(sorted(int(x) for x in h["token_ids"] if int(x) in ts)) for h in matcher.match_tokens(td)}
        preds = {p for p in preds if len(p) >= 2}
        gtot += len(golds)
        hit_g += len(golds & preds)
        raw_tot += len(preds)
    ms_per_sent = (time.perf_counter() - t_m0) * 1000.0 / max(1, len(rows))
    out = {
        "lang": lang,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "sources": [s[2] for s in sources],
        "contiguous": len(contig_list),
        "separable": len(sep_list),
        "slots": len(slot_map),
        "reflexive": len(refl_verbs),
        "flex": len(flex_frame_map),
        "lemmas_full": len(lemmas_clean),
        "lemmas_pruned": len(pruned_lemmas),
        "uk_blocks": uk_blocks,
        "lex_gz_mb": round(lex_gz, 3),
        "lem_gz_mb": round(lem_gz, 3),
        "bundle_gz_mb": round(lex_gz + lem_gz, 3),
        "gold_eval": eval_name,
        "golds": gtot,
        "gold_recall_pct": round(hit_g / max(1, gtot) * 100, 1),
        "raw_prec_pct": round(hit_g / max(1, raw_tot) * 100, 1),
        "ms_per_sent": round(ms_per_sent, 3),
    }
    print(
        f"[{lang}] contig={out['contiguous']:5d} sep={out['separable']:4d} refl={out['reflexive']:4d} flex={out['flex']:3d} | "
        f"lem={out['lemmas_pruned']:6d} | gz={out['bundle_gz_mb']:.3f}MB | "
        f"GOLD({eval_name}) R={out['gold_recall_pct']:4.1f}% rawP={out['raw_prec_pct']:4.1f}% | {out['ms_per_sent']:.3f}ms/s | {out['elapsed_s']}s",
        flush=True,
    )
    return out


def run_selftest() -> tuple[int, int]:
    cases = {
        "en": ["His shoes were completely worn out.", "He turned the bright light off.", "She might change her mind tomorrow."],
        "es": ["No se dio cuenta del error.", "Por fin tuvo lugar la reunión.", "Sin embargo él salió temprano."],
        "ca": ["De fet no va venir ningú.", "A poc a poc va aprendre català.", "Ell va tenir en compte el consell."],
        "fr": ["En fait il ne s'est rien passé.", "Il a pris part au débat.", "Elle se rend compte de son erreur."],
        "de": ["Er ruft seine Mutter morgen an.", "Sie hat sich endlich entschlossen.", "Er weiß, dass er Glück hat."],
        "it": ["Si è reso conto dell'errore.", "A poco a poco capì tutto.", "Nonostante ciò rimase a casa."],
        "pt": ["Por acaso ele chegou cedo.", "Sem dúvida ela tinha razão.", "Ele deu-se conta do problema."],
        "nl": ["Hij belde zijn moeder gisteren op.", "In ieder geval komt hij morgen.", "Zij herinnerde zich dat verhaal."],
        "pl": ["W każdym razie on przyszedł.", "Zdaje się, że ma rację.", "Pod uwagę wzięto ten pomysł."],
        "sv": ["Hon tycker om den boken.", "Han kände igen sin gamla vän.", "I alla fall gick allt bra."],
        "ru": ["Тем не менее он пришёл.", "Она приняла участие в споре.", "С точки зрения науки это верно."],
        "uk": ["Тим не менш він прийшов.", "Він нарешті дійшов висновку.", "З точки зору науки це вірно."],
    }
    hit = tot = 0
    for lang, sents in cases.items():
        import tempfile
        _lx = json.loads((PRUNED_DIR / f"lexicon_{lang}.json").read_text(encoding="utf-8"))
        _lm = json.loads((PRUNED_DIR / f"lemmas_{lang}.json").read_text(encoding="utf-8"))
        _sl = compile_language_slice(lang, _lx, _lm, set(), set(), FLEX_REVERSIBLE_LANGS)
        with tempfile.NamedTemporaryFile(suffix=".bin") as _tf:
            write_mwe1_bundle(Path(_tf.name), {lang: _sl})
            m = BinaryStage1Matcher(lang, Mwe1Reader(Path(_tf.name)).slice_for(lang))
        for s in sents:
            tot += 1
            res = m.match_tokens(_tokenize_surface(s))
            if res:
                hit += 1
            else:
                print(f"  [SELFTEST MISS] {lang}: {s}")
    print(f"Self-test: {hit}/{tot} sentences produced >=1 MWE hit")
    return hit, tot


def main() -> int:
    global KAIKKI_DIR, TRAIN_JSONL, EVAL_DIR, OUT_DIR, PRUNED_DIR
    parser = argparse.ArgumentParser(description="Compile 12-language Stage 1 lexicons from Kaikki dumps")
    parser.add_argument("--kaikki-dir", required=True, type=Path)
    parser.add_argument("--train-jsonl", required=True, type=Path)
    parser.add_argument("--eval-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--books-sentences-dir", type=Path)
    parser.add_argument("--langs", default=",".join(ALL_12))
    args = parser.parse_args()
    KAIKKI_DIR = args.kaikki_dir
    TRAIN_JSONL = args.train_jsonl
    EVAL_DIR = args.eval_dir
    OUT_DIR = args.out_dir
    PRUNED_DIR = OUT_DIR / "pruned"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PRUNED_DIR.mkdir(parents=True, exist_ok=True)
    excl = load_exclusion_set(args.books_sentences_dir)
    langs = [x.strip() for x in args.langs.split(",") if x.strip()]
    results = {lang: compile_language(lang, excl) for lang in langs}
    tot_gz = sum(v["bundle_gz_mb"] for v in results.values())
    st_hit, st_tot = run_selftest() if set(langs) == set(ALL_12) else (0, 0)
    summary = {"total_bundle_gz_mb": round(tot_gz, 3), "selftest": f"{st_hit}/{st_tot}", "langs": results}
    (OUT_DIR / "stage1_stats_12lang.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nALL DONE: total_bundle_gz_mb={tot_gz:.3f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
