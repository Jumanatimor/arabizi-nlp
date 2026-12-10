"""Build the cleaned, line-level dataset from data/dataset.csv (team decisions of 2026-12-09).

Decisions applied (see results/preprocessing_report.md):
  Row level (whole article dropped, logged with a reason):
    * empty Franco or Egyptian
    * Franco is really Arabic script (>30 % of its letters are Arabic)
    * Franco identical to Egyptian
    * exact duplicate (Franco, Egyptian) pair (first copy kept)
  Line level (every row):
    1. split both cells into non-empty lines
    2. pair lines: equal counts -> by position; otherwise similarity alignment
       (src/preprocessing/align.py, 1-1/1-2/2-1/1-3/3-1); only confident links kept
       (skeleton similarity >= 0.6 and length ratio 0.5-1.3). Applied to ALL rows.
    3. TA note 4: remove emoji from both sides
    4. TA notes 2+3: Arabic words in Franco / English words in the target are removed
       together with their partner word (remove_foreign_word_pairs in
       src/preprocessing/split.py: exact match, then fuzzy within 1 letter);
       a line with no confident partner is dropped
    5. TA note 5: Western (and Persian) digits in the TARGET -> Arabic-Indic ٠-٩

The raw line pair (before steps 3-5) is kept next to the cleaned one, so the
baseline can be trained/scored on either version.

Usage (repo root):
    python src/build_clean.py --input data/dataset.csv --outdir data/processed
Outputs:
    data/processed/clean_lines.csv   ID, line_no, aligned, Franco, Egyptian, Franco_raw, Egyptian_raw
    data/processed/dropped_rows.csv  ID, reason, Franco, Egyptian   (texts truncated to 300 chars)
    data/processed/dropped_lines.csv ID, line_no, reason, Franco, Egyptian
    data/processed/word_fixes_sample.csv  first 3,000 lines changed by step 4 (before/after) for spot checks
    data/processed/clean_report.json
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "preprocessing"))
from charsets import RE_ARABIC_LETTER, RE_EMOJI, RE_LATIN  # noqa: E402
from normalize import western_to_arabic_digits  # noqa: E402
from align_fast import align_lines  # noqa: E402  (cached, identical output to preprocessing/align.py)
import importlib.util as _ilu  # noqa: E402
# Load the teammate's preprocessing/split.py by path: src/split.py (our dev split) has the same module name.
_spec = _ilu.spec_from_file_location("teammate_split", os.path.join(HERE, "preprocessing", "split.py"))
_teammate_split = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_teammate_split)
remove_foreign_word_pairs = _teammate_split.remove_foreign_word_pairs  # teammate code, unchanged

MAX_ARABIC_SHARE = 0.30
ALIGN_MIN_SIM, RATIO_MIN, RATIO_MAX = 0.6, 0.5, 1.3
_PERSIAN = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "٠١٢٣٤٥٦٧٨٩")
_SPACES = re.compile(r"[^\S\n]+")


def lines_of(text):
    return [l.strip() for l in text.replace("\r\n", "\n").replace("\r", "\n").split("\n") if l.strip()]


def strip_emoji(s):
    return _SPACES.sub(" ", RE_EMOJI.sub(" ", s)).strip()


def target_digits(s):
    return western_to_arabic_digits(s).translate(_PERSIAN)


def arabic_share(text):
    a, l = len(RE_ARABIC_LETTER.findall(text)), len(RE_LATIN.findall(text))
    return a / (a + l) if (a + l) else 0.0


def process_chunk(rows):
    """rows: list of (ID, Franco, Egyptian). Returns per-row results in order."""
    out = []
    for rid, f, e in rows:
        res = {"id": rid, "hash": hashlib.md5((f + "\x00" + e).encode("utf-8")).digest(),
               "reason": None, "lines": [], "dropped": [], "fixes": [], "c": Counter()}
        out.append(res)
        if not f.strip() or not e.strip():
            res["reason"] = "empty"; res["f"], res["e"] = f[:300], e[:300]; continue
        if arabic_share(f) > MAX_ARABIC_SHARE:
            res["reason"] = "franco_is_arabic"; res["f"], res["e"] = f[:300], e[:300]; continue
        if f.strip() == e.strip():
            res["reason"] = "franco_equals_egyptian"; res["f"], res["e"] = f[:300], e[:300]; continue
        fl, el = lines_of(f), lines_of(e)
        if len(fl) == len(el):
            pairs = [(str(i), 0, a, b) for i, (a, b) in enumerate(zip(fl, el))]
        else:
            res["c"]["rows_aligned"] += 1
            pairs = []
            for k, (a, b, sim) in enumerate(align_lines(fl, el)):
                ratio = len(b) / max(1, len(a))
                if sim >= ALIGN_MIN_SIM and RATIO_MIN <= ratio <= RATIO_MAX:
                    pairs.append((f"a{k}", 1, a, b))
                else:
                    res["dropped"].append((f"a{k}", "alignment_not_confident", a, b))
        for ln, aligned, fr, er in pairs:
            c = res["c"]
            c["line_pairs_in"] += 1
            fc, ec = strip_emoji(fr), strip_emoji(er)
            if (fc, ec) != (fr, er):
                c["lines_emoji_removed"] += 1
            if not fc or not ec:
                res["dropped"].append((ln, "empty_after_emoji", fr, er)); continue
            fixed = remove_foreign_word_pairs(fc, ec, fuzzy=True, max_dist=1)
            if fixed is None:
                why = "arabic_in_franco_no_partner" if RE_ARABIC_LETTER.search(fc) else "latin_in_target_no_partner"
                res["dropped"].append((ln, why, fr, er)); continue
            f2, e2, n_ex, n_fz = fixed
            if n_ex or n_fz:
                c["lines_word_pairs_removed"] += 1
                c["word_pairs_removed_exact"] += n_ex
                c["word_pairs_removed_fuzzy"] += n_fz
                res["fixes"].append((rid, ln, fc, ec, f2, e2))
            e3 = target_digits(e2)
            if e3 != e2:
                c["lines_target_digits_converted"] += 1
            res["lines"].append((ln, aligned, f2, e3, fr, er))
            c["line_pairs_kept"] += 1
    return out


def read_chunks(path, chunksize):
    for df in pd.read_csv(path, dtype=str, encoding="utf-8-sig", keep_default_na=False, chunksize=chunksize):
        yield list(zip(df["ID"], df["Franco"], df["Egyptian"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/dataset.csv")
    ap.add_argument("--outdir", default="data/processed")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--chunksize", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=0, help="debug: stop after ~this many rows")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    t0 = time.time()

    fh = {k: open(os.path.join(args.outdir, f"{k}.csv"), "w", encoding="utf-8", newline="")
          for k in ["clean_lines", "dropped_rows", "dropped_lines", "word_fixes_sample"]}
    w = {k: csv.writer(v, quoting=csv.QUOTE_ALL) for k, v in fh.items()}
    w["clean_lines"].writerow(["ID", "line_no", "aligned", "Franco", "Egyptian", "Franco_raw", "Egyptian_raw"])
    w["dropped_rows"].writerow(["ID", "reason", "Franco", "Egyptian"])
    w["dropped_lines"].writerow(["ID", "line_no", "reason", "Franco", "Egyptian"])
    w["word_fixes_sample"].writerow(["ID", "line_no", "Franco_before", "Egyptian_before", "Franco_after", "Egyptian_after"])

    rep = Counter(); drop_rows = Counter(); drop_lines = Counter(); seen = set(); n_fix = 0

    def consume(results):
        nonlocal n_fix
        for r in results:
            rep["rows_in"] += 1
            reason = r["reason"]
            if reason is None and r["hash"] in seen:
                reason = "duplicate_pair"; r["f"] = r["e"] = ""
            seen.add(r["hash"])
            if reason:
                drop_rows[reason] += 1
                w["dropped_rows"].writerow([r["id"], reason, r["f"], r["e"]])
                continue
            rep["rows_kept"] += 1
            rep.update(r["c"])
            if not r["lines"]:
                rep["rows_with_no_line_left"] += 1
            for ln, aligned, f2, e3, fr, er in r["lines"]:
                w["clean_lines"].writerow([r["id"], ln, aligned, f2, e3, fr, er])
            for ln, why, a, b in r["dropped"]:
                drop_lines[why] += 1
                w["dropped_lines"].writerow([r["id"], ln, why, a, b])
            for fx in r["fixes"]:
                if n_fix < 3000:
                    w["word_fixes_sample"].writerow(fx); n_fix += 1

    pending = []
    with ProcessPoolExecutor(args.workers) as ex:
        for rows in read_chunks(args.input, args.chunksize):
            pending.append(ex.submit(process_chunk, rows))
            while len(pending) >= 2 * args.workers:
                consume(pending.pop(0).result())
                if rep["rows_in"] % 50000 < args.chunksize:
                    print(f"  {rep['rows_in']:,} rows, {rep['line_pairs_kept']:,} line pairs kept ({time.time()-t0:.0f}s)", flush=True)
            if args.limit and rep["rows_in"] + len(pending) * args.chunksize >= args.limit:
                break
        for p in pending:
            consume(p.result())
    for v in fh.values():
        v.close()
    report = {"rows": dict(rep), "dropped_rows": dict(drop_rows), "dropped_lines": dict(drop_lines),
              "seconds": round(time.time() - t0)}
    with open(os.path.join(args.outdir, "clean_report.json"), "w", encoding="utf-8") as fr:
        json.dump(report, fr, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
