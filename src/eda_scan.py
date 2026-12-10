"""One streaming pass over dataset.csv that collects every statistic the EDA needs.

The dataset is ~3.2 GB (542,947 rows; each row is a multi-line *article*),
so it is read in chunks and processed in parallel worker processes.
Results are merged and pickled to results/eda/eda_stats.pkl; the notebook
notebooks/01_eda.ipynb only loads that pickle (and re-runs this scan if missing).

Usage (from the repo root):
    python src/eda_scan.py --input data/dataset.csv --out results/eda/eda_stats.pkl

Word-level statistics (word pairs, letter associations, spelling variants) are
computed on a deterministic 10% sample of rows (row_index % 10 == 0) to keep
memory bounded; everything else uses all rows.
"""
import argparse
import hashlib
import os
import pickle
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from charsets import (RE_ARABIC_LETTER, RE_EMOJI, RE_EASTERN_DIGIT, RE_LATIN, RE_LAUGH_ARABIC,  # noqa: E402
                      RE_LAUGH_FRANCO, RE_NUMBER_TOKEN, RE_ODD_SPACE, RE_REPEAT3, RE_TASHKEEL,
                      RE_TATWEEL, RE_UPPER, RE_URL, RE_EMAIL, RE_WESTERN_DIGIT, RE_ZERO_WIDTH,
                      RE_LATIN_EXT)

SAMPLE_MOD = 10            # word-level stats on rows with index % SAMPLE_MOD == 0
MAX_EX = 25                # examples kept per category
EDGE_PUNCT = re.compile(r"^[^\w]+|[^\w]+$")
FRANCO_UNITS = ["2", "3", "5", "6", "7", "8", "9", "3'", "7'", "6'", "9'",
                "sh", "ch", "kh", "gh", "th", "dh", "ou", "oo", "ee", "aa", "ei", "ai", "ay",
                "q", "x", "c", "v", "p", "z", "j", "g", "y", "w", "o", "u", "e", "i", "a"]
ARABIC_LETTER_SET = set(chr(c) for c in range(0x0621, 0x064B)) - {"ـ"}


def h8(s: str) -> bytes:
    return hashlib.md5(s.encode("utf-8")).digest()[:8]


def nonempty_lines(t):
    return [l.strip() for l in t.split("\n") if l.strip()]


def core(tok: str) -> str:
    return EDGE_PUNCT.sub("", tok)


def add_ex(d, key, item):
    lst = d[key]
    if len(lst) < MAX_EX:
        lst.append(item)


def scan_chunk(args):
    start_idx, ids, F, E = args
    out = {
        "n": len(ids), "ids": list(ids), "hash_f": [], "hash_e": [], "hash_fe": [],
        "row": defaultdict(list), "line": defaultdict(list),
        "chars_f": Counter(), "chars_e": Counter(),
        "flags": Counter(),              # number of ROWS with a property
        "tok": Counter(),                # number of TOKENS with a property
        "ex": defaultdict(list),
        # word-level (sampled rows)
        "pairs": Counter(), "n_wordpairs": 0,
        "unit_n": Counter(), "unit_letter": defaultdict(Counter), "letter_df": Counter(),
        "num_to_tgt": Counter(), "laugh_to_tgt": Counter(), "repeat_pairs": Counter(),
        "url_to_tgt": Counter(), "misaligned": [],
        "arabic_share_f": [],
    }
    R, L, X = out["row"], out["line"], out["ex"]
    for k, (rid, f, e) in enumerate(zip(ids, F, E)):
        idx = start_idx + k
        f = "" if f is None else f
        e = "" if e is None else e
        out["hash_f"].append(h8(f)); out["hash_e"].append(h8(e)); out["hash_fe"].append(h8(f + "\x00" + e))
        if not f.strip():
            out["flags"]["empty_franco"] += 1
        if not e.strip():
            out["flags"]["empty_egyptian"] += 1
        out["chars_f"].update(f); out["chars_e"].update(e)
        fw, ew = f.split(), e.split()
        fl, el = nonempty_lines(f), nonempty_lines(e)
        R["f_chars"].append(len(f)); R["e_chars"].append(len(e))
        R["f_words"].append(len(fw)); R["e_words"].append(len(ew))
        R["f_lines_raw"].append(f.count("\n") + 1); R["e_lines_raw"].append(e.count("\n") + 1)
        R["f_lines"].append(len(fl)); R["e_lines"].append(len(el))

        # ----- row-level flags -----
        def flag(name, cond, ex=None):
            if cond:
                out["flags"][name] += 1
                if ex is not None:
                    add_ex(X, name, ex)

        a_f, l_f = len(RE_ARABIC_LETTER.findall(f)), len(RE_LATIN.findall(f))
        share = a_f / (a_f + l_f) if (a_f + l_f) else 0.0
        out["arabic_share_f"].append(share)
        flag("franco_has_upper", RE_UPPER.search(f))
        flag("franco_has_digit", RE_WESTERN_DIGIT.search(f))
        flag("franco_has_eastern_digit", RE_EASTERN_DIGIT.search(f))
        flag("franco_has_arabic_letter", a_f > 0)
        flag("franco_mostly_arabic(>30%)", share > 0.3, (rid, f[:200], e[:200]))
        flag("franco_has_emoji", RE_EMOJI.search(f))
        flag("egyptian_has_emoji", RE_EMOJI.search(e))
        flag("franco_has_zero_width", RE_ZERO_WIDTH.search(f))
        flag("egyptian_has_zero_width", RE_ZERO_WIDTH.search(e))
        flag("franco_has_odd_space", RE_ODD_SPACE.search(f))
        flag("egyptian_has_odd_space", RE_ODD_SPACE.search(e))
        flag("franco_has_accented_latin", RE_LATIN_EXT.search(f))
        flag("egyptian_has_latin", RE_LATIN.search(e))
        flag("egyptian_has_western_digit", RE_WESTERN_DIGIT.search(e))
        flag("egyptian_has_eastern_digit", RE_EASTERN_DIGIT.search(e))
        flag("egyptian_has_tashkeel", RE_TASHKEEL.search(e))
        flag("egyptian_has_tatweel", RE_TATWEEL.search(e))
        flag("franco_has_url", RE_URL.search(f))
        flag("egyptian_has_url", RE_URL.search(e))
        flag("franco_has_email", RE_EMAIL.search(f))
        flag("franco_has_laugh", RE_LAUGH_FRANCO.search(f))
        flag("egyptian_has_laugh", RE_LAUGH_ARABIC.search(e))
        flag("franco_has_blank_lines", len(fl) < f.count("\n") + 1)
        flag("egyptian_has_blank_lines", len(el) < e.count("\n") + 1)
        flag("line_count_mismatch", len(fl) != len(el))
        flag("line_count_mismatch_raw", f.count("\n") != e.count("\n"))
        flag("franco_equals_egyptian", f == e and f != "", (rid, f[:200], e[:200]))

        # ----- token-level counts (all rows) -----
        for t in fw:
            out["tok"]["franco_tokens"] += 1
            if RE_ARABIC_LETTER.search(t):
                out["tok"]["franco_arabic_tokens"] += 1
                if RE_LATIN.search(t):
                    out["tok"]["franco_mixed_script_tokens"] += 1
                    add_ex(X, "franco_mixed_script_token", t)
                else:
                    add_ex(X, "franco_arabic_token", t)
            if RE_REPEAT3.search(t):
                out["tok"]["franco_repeat3_tokens"] += 1
                add_ex(X, "franco_repeat3_token", t)
            if RE_NUMBER_TOKEN.match(t):
                out["tok"]["franco_number_tokens"] += 1
            if RE_UPPER.search(t):
                out["tok"]["franco_upper_tokens"] += 1
        for t in ew:
            out["tok"]["egyptian_tokens"] += 1
            if RE_LATIN.search(t):
                out["tok"]["egyptian_latin_tokens"] += 1
                add_ex(X, "egyptian_latin_token", t)
            if re.search(r"([ء-ي])\1{2,}", t):
                out["tok"]["egyptian_repeat3_tokens"] += 1
                add_ex(X, "egyptian_repeat3_token", t)

        # ----- line-level (only rows whose non-empty line counts match) -----
        if len(fl) != len(el):
            continue
        sampled = idx % SAMPLE_MOD == 0
        for lf, le in zip(fl, el):
            tf, te = lf.split(), le.split()
            L["f_chars"].append(len(lf)); L["e_chars"].append(len(le))
            L["f_words"].append(len(tf)); L["e_words"].append(len(te))
            if len(tf) != len(te):
                if sampled and len(out["misaligned"]) < 200 and len(lf) < 160:
                    out["misaligned"].append((lf, le))
                continue
            if not sampled:
                continue
            for a, b in zip(tf, te):
                ca, cb = core(a.lower()), core(b)
                if not ca or not cb:
                    continue
                out["n_wordpairs"] += 1
                out["pairs"][(ca, cb)] += 1
                # letter association: does Arabic letter X appear in target when unit U in source?
                if not RE_LATIN.search(cb) and not RE_ARABIC_LETTER.search(ca):
                    letters = set(cb) & ARABIC_LETTER_SET
                    out["letter_df"].update(letters)
                    out["unit_n"]["__all__"] += 1
                    for u in FRANCO_UNITS:
                        if u in ca:
                            out["unit_n"][u] += 1
                            out["unit_letter"][u].update(letters)
                if RE_NUMBER_TOKEN.match(a):
                    out["num_to_tgt"][(ca, cb)] += 1
                if RE_LAUGH_FRANCO.fullmatch(ca):
                    out["laugh_to_tgt"][(ca, cb)] += 1
                if RE_REPEAT3.search(ca):
                    out["repeat_pairs"][(ca, cb)] += 1
                if RE_URL.search(a):
                    out["url_to_tgt"][(a, b)] += 1
    out["row"] = {k: np.asarray(v, dtype=np.int32) for k, v in R.items()}
    out["line"] = {k: np.asarray(v, dtype=np.int32) for k, v in L.items()}
    out["arabic_share_f"] = np.asarray(out["arabic_share_f"], dtype=np.float32)
    return out


def merge(acc, part):
    if acc is None:
        part["row"] = {k: [v] for k, v in part["row"].items()}
        part["line"] = {k: [v] for k, v in part["line"].items()}
        part["arabic_share_f"] = [part["arabic_share_f"]]
        return part
    acc["n"] += part["n"]
    for k in ["ids", "hash_f", "hash_e", "hash_fe", "misaligned"]:
        acc[k].extend(part[k])
    for k in ["row", "line"]:
        for kk, v in part[k].items():
            acc[k].setdefault(kk, []).append(v)
    acc["arabic_share_f"].append(part["arabic_share_f"])
    for k in ["chars_f", "chars_e", "flags", "tok", "pairs", "unit_n", "letter_df",
              "num_to_tgt", "laugh_to_tgt", "repeat_pairs", "url_to_tgt"]:
        acc[k].update(part[k])
    acc["n_wordpairs"] += part["n_wordpairs"]
    for u, c in part["unit_letter"].items():
        acc["unit_letter"][u].update(c)
    for k, lst in part["ex"].items():
        room = MAX_EX - len(acc["ex"][k])
        if room > 0:
            acc["ex"][k].extend(lst[:room])
    return acc


def chunks(path, chunksize):
    start = 0
    for df in pd.read_csv(path, dtype=str, encoding="utf-8-sig", keep_default_na=False,
                          chunksize=chunksize):
        yield start, df["ID"].tolist(), df["Franco"].tolist(), df["Egyptian"].tolist()
        start += len(df)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/dataset.csv")
    ap.add_argument("--out", default="results/eda/eda_stats.pkl")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chunksize", type=int, default=4000)
    ap.add_argument("--limit", type=int, default=0, help="debug: stop after this many rows")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    t0 = time.time()
    acc, pending = None, []
    with ProcessPoolExecutor(args.workers) as ex:
        for job in chunks(args.input, args.chunksize):
            pending.append(ex.submit(scan_chunk, job))
            while len(pending) >= 2 * args.workers:      # bounded queue: keep memory flat
                acc = merge(acc, pending.pop(0).result())
            if args.limit and job[0] + len(job[1]) >= args.limit:
                break
        for fut in pending:
            acc = merge(acc, fut.result())
            print(f"  merged {acc['n']:,} rows  ({time.time() - t0:.0f}s)", flush=True)
    for k in ["row", "line"]:
        acc[k] = {kk: np.concatenate(v) for kk, v in acc[k].items()}
    acc["arabic_share_f"] = np.concatenate(acc["arabic_share_f"])
    acc["unit_letter"] = dict(acc["unit_letter"])
    acc["ex"] = dict(acc["ex"])
    # prune the word-pair table to pairs seen >= 2 times plus a 'singletons' count (keeps pickle small)
    singles = sum(1 for c in acc["pairs"].values() if c == 1)
    acc["pairs_singletons"] = singles
    acc["pairs_types_total"] = len(acc["pairs"])
    acc["meta"] = {"input": args.input, "sample_mod": SAMPLE_MOD, "seconds": time.time() - t0}
    with open(args.out, "wb") as fh:
        pickle.dump(acc, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"done: {acc['n']:,} rows in {time.time() - t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
