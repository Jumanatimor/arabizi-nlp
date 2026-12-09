"""
Step 1 of preprocessing: load the raw data, clean the text, drop unusable rows.

Every rule here works on one row at a time and learns nothing from the data,
so it is safe to run before the train/dev split. Rules follow the TA's notes:
emojis removed (note 4), target digits converted to Arabic-Indic (note 5).
Arabic words in Franco / English words in the target (notes 2 and 3) are
handled line by line in the next step, except rows that are almost all Arabic.

Usage (from the repo root, arabizi-nlp/):
    python src/preprocessing/clean.py --input data/raw/dataset.csv --outdir data/processed
    python src/preprocessing/clean.py --input data/samples/sample_500.xlsx --outdir data/processed

Reads the file in chunks, so it works on the full 542,947-row dataset without
loading everything into memory at once.

Outputs (in --outdir):
    step1_clean.csv     ID, Franco, Egyptian  (the rows we keep)
    step1_dropped.csv   ID, Franco, Egyptian, reason  (every row we removed, and why)
    step1_report.json   counts for the report
"""

import argparse
import csv
import hashlib
import json
import os
import re
import unicodedata

import pandas as pd

# ---------------------------------------------------------------------------
# Cleaning rules
# ---------------------------------------------------------------------------

# Invisible characters that carry no meaning: zero-width spaces/joiners,
# left-to-right / right-to-left marks and embeddings, byte-order mark, soft hyphen.
INVISIBLE = re.compile("[​-‏‪-‮⁦-⁩﻿­]")

# Emojis and pictographic symbols (TA note 4: remove them). Covers emoji blocks,
# flags, misc symbols and dingbats (e.g. ♥ ❄ ✔), and the emoji variation selector.
EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿⬀-⯿︎️]")

# Any horizontal whitespace that is not a plain space (tab, no-break space,
# thin space, ...). Newlines are NOT included: they mark line boundaries,
# which the line splitting step uses to align Franco and Arabic.
ODD_SPACES = re.compile(r"[^\S\n ]")
MULTI_SPACE = re.compile(r" {2,}")

# In Franco, an apostrophe after a digit is part of a letter: 7' = خ, 3' = غ,
# '6 = ظ. Writers type it with several different quote characters
# (sample: "mte7’ames", "betet3’azel"), so we map them all to the plain '.
APOSTROPHE_VARIANTS = {"’": "'", "‘": "'", "`": "'",
                       "´": "'", "ʼ": "'", "′": "'"}

# Digits (TA note 5): the test targets write numbers with Arabic-Indic digits
# (١٢٣), so every Western digit in the TARGET becomes Arabic-Indic. Persian
# digits (۱۲۳) are mapped to the same Arabic-Indic set.
# In FRANCO we do the opposite (Arabic-Indic -> Western), because Franco input
# is typed with Western digits; this only affects a handful of rows.
WESTERN = "0123456789"
ARABIC_INDIC = "٠١٢٣٤٥٦٧٨٩"
PERSIAN = "۰۱۲۳۴۵۶۷۸۹"
TARGET_DIGITS = str.maketrans(WESTERN + PERSIAN, ARABIC_INDIC * 2)
FRANCO_MAP = str.maketrans({**APOSTROPHE_VARIANTS,
                            **dict(zip(ARABIC_INDIC, WESTERN)),
                            **dict(zip(PERSIAN, WESTERN))})

ARABIC_CHAR = re.compile("[؀-ۿݐ-ݿﭐ-﷿ﹰ-ﻼ]")
LATIN_CHAR = re.compile("[A-Za-z]")

# A Franco cell that is more than this share Arabic letters is not Arabizi:
# the whole row is Arabic typed in the wrong column, so we drop the row.
# Rows with only a FEW Arabic words are kept here and handled line by line
# in the next step (TA note 2).
MAX_ARABIC_SHARE_IN_FRANCO = 0.30


def clean_common(text: str) -> str:
    """Rules applied to BOTH columns."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")   # one newline style
    text = unicodedata.normalize("NFC", text)                # one encoding per character
    text = INVISIBLE.sub("", text)
    text = EMOJI.sub(" ", text)
    text = ODD_SPACES.sub(" ", text)
    text = MULTI_SPACE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return text.strip()


def clean_franco(text: str) -> str:
    """Franco = model input. Case, digits, punctuation and apostrophes are
    KEPT; only apostrophe variants and Arabic-Indic digits are unified.
    predict.py must call this same function on the test inputs."""
    return clean_common(text).translate(FRANCO_MAP)


def clean_egyptian(text: str) -> str:
    """Egyptian = target. Kept close to raw (diacritics, tatweel, hamza forms
    untouched); only digits are converted to Arabic-Indic to match the test set."""
    return clean_common(text).translate(TARGET_DIGITS)


def arabic_share(text: str) -> float:
    a = len(ARABIC_CHAR.findall(text))
    l = len(LATIN_CHAR.findall(text))
    return a / (a + l) if (a + l) else 0.0


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def read_chunks(path: str, chunksize: int):
    if path.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(path, dtype=str)
        for i in range(0, len(df), chunksize):
            yield df.iloc[i:i + chunksize]
    else:
        yield from pd.read_csv(path, dtype=str, encoding="utf-8-sig",
                               keep_default_na=False, chunksize=chunksize)


def pair_hash(f: str, e: str) -> bytes:
    return hashlib.md5((f + "\x00" + e).encode("utf-8")).digest()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="dataset.csv or sample_500.xlsx")
    ap.add_argument("--outdir", default="data/processed")
    ap.add_argument("--chunksize", type=int, default=50_000)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    kept_path = os.path.join(args.outdir, "step1_clean.csv")
    drop_path = os.path.join(args.outdir, "step1_dropped.csv")
    report = {"rows_in": 0, "rows_kept": 0,
              "dropped": {"empty": 0, "franco_is_arabic": 0, "duplicate_pair": 0},
              "changed": {"franco": 0, "egyptian": 0},
              "rows_with_emoji_removed": 0,
              "egyptian_rows_digits_converted": 0,
              "franco_has_some_arabic_but_kept": 0,
              "duplicate_franco_different_target": 0}
    seen_pairs, seen_franco = set(), set()

    with open(kept_path, "w", encoding="utf-8", newline="") as fk, \
         open(drop_path, "w", encoding="utf-8", newline="") as fd:
        wk = csv.writer(fk, quoting=csv.QUOTE_ALL)
        wd = csv.writer(fd, quoting=csv.QUOTE_ALL)
        wk.writerow(["ID", "Franco", "Egyptian"])
        wd.writerow(["ID", "Franco", "Egyptian", "reason"])

        for chunk in read_chunks(args.input, args.chunksize):
            chunk = chunk.fillna("")
            for id_, f_raw, e_raw in zip(chunk["ID"], chunk["Franco"], chunk["Egyptian"]):
                report["rows_in"] += 1
                f_raw, e_raw = str(f_raw), str(e_raw)
                f, e = clean_franco(f_raw), clean_egyptian(e_raw)
                report["changed"]["franco"] += f != f_raw
                report["changed"]["egyptian"] += e != e_raw
                report["rows_with_emoji_removed"] += bool(EMOJI.search(f_raw) or EMOJI.search(e_raw))
                report["egyptian_rows_digits_converted"] += any(c in e_raw for c in WESTERN + PERSIAN)

                reason = None
                if not f or not e:
                    reason = "empty"
                else:
                    share = arabic_share(f)
                    if share > MAX_ARABIC_SHARE_IN_FRANCO:
                        reason = "franco_is_arabic"
                    else:
                        report["franco_has_some_arabic_but_kept"] += share > 0
                        h = pair_hash(f, e)
                        if h in seen_pairs:
                            reason = "duplicate_pair"
                        else:
                            seen_pairs.add(h)
                            hf = hashlib.md5(f.encode("utf-8")).digest()
                            if hf in seen_franco:
                                report["duplicate_franco_different_target"] += 1
                            seen_franco.add(hf)

                if reason:
                    report["dropped"][reason] += 1
                    wd.writerow([id_, f, e, reason])
                else:
                    report["rows_kept"] += 1
                    wk.writerow([id_, f, e])
            print(f"  processed {report['rows_in']:,} rows, kept {report['rows_kept']:,}")

    with open(os.path.join(args.outdir, "step1_report.json"), "w") as fr:
        json.dump(report, fr, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
