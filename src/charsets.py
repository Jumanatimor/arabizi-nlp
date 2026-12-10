"""Shared character classes and regexes for EDA, normalization and baselines.

Everything here is hand-written (Unicode ranges); nothing is learned from data.
"""
import re

# --- Arabic script ----------------------------------------------------------
ARABIC_LETTERS = "ء-غف-يٱ-ۓ"     # hamza..ya, plus extended letters
TASHKEEL = "ً-ْٰ"                                 # fathatan..sukun, superscript alef
TATWEEL = "ـ"
ARABIC_INDIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"
PERSIAN_DIGITS = "۰۱۲۳۴۵۶۷۸۹"
WESTERN_DIGITS = "0123456789"

RE_ARABIC_LETTER = re.compile(f"[{ARABIC_LETTERS}]")
RE_ARABIC_WORD = re.compile(f"[{ARABIC_LETTERS}{TASHKEEL}{TATWEEL}]+")
RE_TASHKEEL = re.compile(f"[{TASHKEEL}]")
RE_TATWEEL = re.compile(TATWEEL)
RE_LATIN = re.compile("[A-Za-z]")
RE_LATIN_EXT = re.compile("[À-ɏ]")                     # accented Latin (é, ü, ...)
RE_UPPER = re.compile("[A-Z]")
RE_WESTERN_DIGIT = re.compile("[0-9]")
RE_EASTERN_DIGIT = re.compile(f"[{ARABIC_INDIC_DIGITS}{PERSIAN_DIGITS}]")

# --- Invisible / odd whitespace --------------------------------------------
# zero-width space/non-joiner/joiner, LRM/RLM, bidi embeddings & isolates, BOM, soft hyphen, word joiner
ZERO_WIDTH = "​-‏‪-‮⁠-⁤⁦-⁩﻿­"
RE_ZERO_WIDTH = re.compile(f"[{ZERO_WIDTH}]")
# whitespace other than plain space and newline (tab, NBSP, thin space, ideographic space, \r, ...)
RE_ODD_SPACE = re.compile(r"[^\S\n ]")

# --- Emoji / pictographs -----------------------------------------------------
EMOJI_RANGES = (
    "\U0001F000-\U0001FAFF"   # mahjong..symbols & pictographs ext-A (incl. emoticons, flags, transport)
    "☀-➿"           # misc symbols + dingbats (☀ ♥ ✔ ❤)
    "⬀-⯿"           # misc symbols & arrows (⭐ ⬆)
    "︎️"            # variation selectors
    "⃣"                  # combining keycap
    "\U000E0020-\U000E007F"   # tag characters (flag sequences)
)
RE_EMOJI = re.compile(f"[{EMOJI_RANGES}]")

# --- Content patterns --------------------------------------------------------
RE_URL = re.compile(r"(?:https?://|www\.)\S+|\b\S+\.(?:com|org|net|eg|io|gov|edu)(?:/\S*)?\b", re.I)
RE_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
RE_LAUGH_FRANCO = re.compile(r"\b(?:(?:ha){2,}h?|(?:he){2,}h?|h{3,}|(?:ah){2,}|lo+l|l+o+l+)\b", re.I)
RE_LAUGH_ARABIC = re.compile("ه{3,}|(?:ها){2,}")
# A "real number" token in Franco: only digits plus number punctuation (2020, 3.5, 10%, 1,000, 12/5)
RE_NUMBER_TOKEN = re.compile(r"^[\(\[]?[+-]?\d+(?:[.,:/]\d+)*%?[\)\].,;:!?]*$")
RE_REPEAT3 = re.compile(r"(.)\1{2,}")
