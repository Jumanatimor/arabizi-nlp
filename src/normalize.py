"""Config-driven SOURCE (Franco) normalization, plus analysis-only target helpers.

Every step is a pure per-string function: it learns nothing from data, so the
same call is used on train, dev and the hidden test at inference time:

    from normalize import load_config, normalize_franco
    cfg = load_config("configs/normalize.json")
    x = normalize_franco(raw_franco_text, cfg)

Steps (in the order applied; each one switchable in the config dict):
    nfkc               Unicode NFKC (full-width letters, ligatures, compatibility digits)
    remove_zero_width  zero-width chars, bidi marks, BOM, soft hyphen
    remove_emoji       emoji / pictographs (TA note 4)
    unify_apostrophes  ’ ‘ ` ´ ʼ ′ -> '   (3' = غ, 7' = خ ...)
    eastern_digits     Arabic-Indic / Persian digits in Franco -> Western 0-9
    lowercase          A-Z -> a-z
    squash_repeats     0 = off; N = runs of 3+ identical LETTERS cut to N (digits never touched)
    punct_spacing      "keep" | "separate"  (put spaces around punctuation)
    arabic_in_franco   "keep" | "remove"    (Arabic-script tokens in the input)
    attach_article     "el ta2a" -> "elta2a"   (target writes ال attached)
    attach_clitics     "w el beet" -> "welbeet" (و/ب/ل/ف + word are one Arabic word)
    whitespace         collapse runs of spaces/tabs, strip each line
    drop_blank_lines   remove empty lines (Franco has blank lines the target lacks)

Digits 2/3/5/6/7/8/9 are NEVER removed: they are letters in Arabizi.

The TARGET is never normalized for training or scoring. `normalize_target_for_analysis`
exists only to measure how much error comes from orthographic variants.
"""
from __future__ import annotations

import json
import os
import re
import sys
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from charsets import (ARABIC_INDIC_DIGITS, PERSIAN_DIGITS, RE_ARABIC_WORD, RE_EMOJI,  # noqa: E402
                      RE_TASHKEEL, RE_TATWEEL, RE_ZERO_WIDTH, WESTERN_DIGITS)

DEFAULT_CONFIG = {
    "nfkc": True,
    "remove_zero_width": True,
    "remove_emoji": True,
    "unify_apostrophes": True,
    "eastern_digits": True,
    "lowercase": True,
    "squash_repeats": 2,
    "punct_spacing": "keep",
    "arabic_in_franco": "keep",
    "attach_article": False,
    "attach_clitics": False,
    "whitespace": True,
    "drop_blank_lines": True,
}

# Everything switched off = the raw text (used as the ablation reference point).
RAW_CONFIG = {k: (False if isinstance(v, bool) else ("keep" if isinstance(v, str) else 0))
              for k, v in DEFAULT_CONFIG.items()}

_APOS = str.maketrans({c: "'" for c in "’‘`´ʼ′"})
_EAST2WEST = str.maketrans(ARABIC_INDIC_DIGITS + PERSIAN_DIGITS, WESTERN_DIGITS * 2)
_WEST2EAST = str.maketrans(WESTERN_DIGITS, ARABIC_INDIC_DIGITS)
_HSPACE = re.compile(r"[^\S\n]+")
_PUNCT = re.compile(r"([^\w\s'])")          # apostrophe is part of letters (3', 7')
# "el ta2a" -> "elta2a" (the target writes the article attached: الطاقة)
_ARTICLE = re.compile(r"(?<![\w'])(el|il|al)[ \t]+(?=[a-z0-9'])", re.I)
# "w el beet" -> "welbeet", "b el 3arabeya" -> "bel3arabeya": one-letter clitics written apart
_CLITIC = re.compile(r"(?<![\w'])(w|we|wa|b|be|bi|l|le|li|f|fa|bel|wel|lel|fel)[ \t]+(?=[a-z0-9'])", re.I)
_REPEAT_LETTER = {n: re.compile(r"([^\W\d_])\1{2,}") for n in (1, 2)}


def load_config(path: str | None = None) -> dict:
    cfg = dict(DEFAULT_CONFIG)
    if path:
        with open(path, encoding="utf-8") as fh:
            cfg.update(json.load(fh))
    return cfg


def squash_repeats(text: str, n: int) -> str:
    """Cut runs of 3+ identical letters to n letters ('3ayzaaaa' -> '3ayzaa' for n=2).
    Digits are never squashed (1000 stays 1000; '333' would also stay)."""
    if not n:
        return text
    return _REPEAT_LETTER[n].sub(lambda m: m.group(1) * n, text)


def normalize_franco(text: str, cfg: dict | None = None) -> str:
    """Apply the configured steps to one Franco string (may contain newlines)."""
    cfg = DEFAULT_CONFIG if cfg is None else cfg
    if text is None:
        return ""
    t = str(text).replace("\r\n", "\n").replace("\r", "\n")
    if cfg.get("nfkc"):
        t = unicodedata.normalize("NFKC", t)
    if cfg.get("remove_zero_width"):
        t = RE_ZERO_WIDTH.sub("", t)
    if cfg.get("remove_emoji"):
        t = RE_EMOJI.sub(" ", t)
    if cfg.get("unify_apostrophes"):
        t = t.translate(_APOS)
    if cfg.get("eastern_digits"):
        t = t.translate(_EAST2WEST)
    if cfg.get("lowercase"):
        t = t.lower()
    if cfg.get("squash_repeats"):
        t = squash_repeats(t, int(cfg["squash_repeats"]))
    if cfg.get("punct_spacing") == "separate":
        t = _PUNCT.sub(r" \1 ", t)
    if cfg.get("arabic_in_franco") == "remove":
        t = RE_ARABIC_WORD.sub(" ", t)
    if cfg.get("attach_article"):
        t = _ARTICLE.sub(r"\1", t)
    if cfg.get("attach_clitics"):
        t = _CLITIC.sub(r"\1", t)
    if cfg.get("whitespace"):
        t = "\n".join(_HSPACE.sub(" ", line).strip() for line in t.split("\n"))
    if cfg.get("drop_blank_lines"):
        t = "\n".join(line for line in t.split("\n") if line.strip())
    return t


# ---------------------------------------------------------------------------
# Target-side helpers
# ---------------------------------------------------------------------------

_ALEF = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ة": "ه", "ى": "ي"})


def normalize_target_for_analysis(text: str) -> str:
    """ANALYSIS ONLY (never for training/scoring): unify alef forms, ة->ه, ى->ي,
    drop tashkeel and tatweel. Lets us measure how much CER is 'orthographic'."""
    t = RE_TASHKEEL.sub("", text)
    t = RE_TATWEEL.sub("", t)
    return t.translate(_ALEF)


def western_to_arabic_digits(text: str) -> str:
    """0-9 -> ٠-٩ (TA note 5: hidden-test targets write numbers with Arabic-Indic digits)."""
    return text.translate(_WEST2EAST)
