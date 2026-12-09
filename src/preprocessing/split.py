"""
Step 2 of preprocessing: train/validation/test split by article, then line pairs.

Usage (from the repo root, arabizi-nlp/), after clean.py:
    python src/preprocessing/split.py --input data/processed/step1_clean.csv --outdir data/processed

Order (nothing learned from validation/test ever reaches training):
  1. Split whole ARTICLES (rows) into train 60% / validation 20% / test 20%
     with a fixed seed, so lines from one article never land in two splits.
     The input is clean.py's output, so rows clean.py dropped (all-Arabic
     Franco, empty, duplicates) never reach any split.
  2. Cut each article into line pairs. Same number of lines on both sides:
     line i goes with line i. Different numbers: lines are ALIGNED by
     similarity (align.py), allowing one line to match 2 or 3 lines on the
     other side; only confident links are kept.
  3. TA notes 2 and 3, applied to ALL splits (the TA says the test set has
     none of these): an English word in the target is removed together with
     its partner in Franco, and an Arabic word in Franco together with its
     partner in the target. Partners are found by exact match first, then by
     similarity (feيروس ~ فيروس). No confident partner -> the line is dropped.
  4. Training only: split long lines at sentence ends, and drop pairs whose
     length ratio or skeleton similarity says the target is not a
     transliteration of the input.
     Validation and test stay unfiltered, so their scores are honest.

Outputs (in --outdir):
    splits/{train,validation,test}_ids.txt   article IDs per split (share these!)
    train.csv, validation.csv, test.csv      doc_id, line_no, Franco, Egyptian
    validation_docs.csv, test_docs.csv       whole articles, for document-level scoring
    dropped_lines.csv                          every dropped pair + reason (for EDA)
    split_report.json                          counts for the report
"""

import argparse
import csv
import json
import os
import random
import re
from collections import Counter

import pandas as pd

from align import align_lines, arabic_skeleton, edit_dist, edit_sim, line_sim, mixed_skeleton

ARABIC_LETTER = re.compile("[ء-يـٱ-ۓ]")  # letters + tatweel
LATIN_LETTER = re.compile("[A-Za-z]")
SENT_END_FRANCO = re.compile(r"(?<=[.!?])\s+")
SENT_END_EGYPTIAN = re.compile(r"(?<=[.!?؟])\s+")


TO_WESTERN = str.maketrans("\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669", "0123456789")
EDGE_PUNCT = re.compile(r"^[^\w]+|[^\w]+$")


def core(token):
    """Token without surrounding punctuation, lowercased, digits made Western,
    so 'XML,' in Franco matches 'XML،' or '(xml)' in the target."""
    return EDGE_PUNCT.sub("", token.translate(TO_WESTERN)).lower()


def remove_foreign_word_pairs(f, e, fuzzy=True, min_sim=0.7, max_dist=None):
    """TA notes 2 and 3, word level.
    - Latin word in the target -> find its partner in Franco, remove both.
    - Arabic word in Franco    -> find its partner in the target, remove both.
    First we try an EXACT match. If that fails and fuzzy=True, we look for the
    most SIMILAR word near the same position in the other line:
      * English in target: closest Franco word by spelling ('DNSCrypt' ~ 'dnscrypt,'),
        or a Franco word that contains it ('بـOpenDNS' ~ 'b-OpenDNS').
      * Arabic in Franco: compare consonant skeletons, so 'feيروس' (F R S)
        matches 'فيروس' (F R S) and 'khلال' matches 'خلال'.
    If a foreign word still has no confident partner, return None (line dropped).
    Returns (franco, egyptian, n_exact, n_fuzzy) or None."""
    ft, et = f.split(), e.split()
    if not any(LATIN_LETTER.search(t) for t in et) and not any(ARABIC_LETTER.search(t) for t in ft):
        return f, e, 0, 0
    f_keep, e_keep = [True] * len(ft), [True] * len(et)
    f_core, e_core = [core(t) for t in ft], [core(t) for t in et]
    n_exact = n_fuzzy = 0

    def exact(c, dst_core, dst_keep):
        for j, d in enumerate(dst_core):
            if dst_keep[j] and d and d == c:
                return j
        return None

    def window(i, n_src, n_dst):
        """Positions in the other line close to where word i should be."""
        centre = i * n_dst / max(1, n_src)
        w = max(3, int(0.15 * n_dst))
        return range(max(0, int(centre - w)), min(n_dst, int(centre + w) + 1))

    def close_enough(a, b):
        """max_dist set: at most that many different letters (absolute distance).
        Otherwise: similarity ratio >= min_sim. Returns a score, higher = better, or None."""
        if max_dist is not None:
            d = edit_dist(a, b)
            return -d if d <= max_dist and d < max(len(a), len(b)) else None
        s = edit_sim(a, b)
        return s if s >= min_sim else None

    def fuzzy_latin(i):
        latin = "".join(LATIN_LETTER.findall(et[i])).lower()
        best, best_j = None, None
        for j in window(i, len(et), len(ft)):
            if not f_keep[j]:
                continue
            fl = "".join(LATIN_LETTER.findall(ft[j])).lower()
            if not fl:
                continue
            s = 1.0 if (len(latin) >= 3 and latin in fl) else close_enough(latin, fl)
            if s is not None and (best is None or s > best):
                best, best_j = s, j
        return best_j

    def fuzzy_arabic(i):
        sk = mixed_skeleton(ft[i])
        if len(sk) < 2:
            return None
        best, best_j = None, None
        for j in window(i, len(ft), len(et)):
            if not e_keep[j]:
                continue
            s = close_enough(sk, arabic_skeleton(et[j]))
            if s is not None and (best is None or s > best):
                best, best_j = s, j
        return best_j

    for i, t in enumerate(et):                       # English in the target
        if LATIN_LETTER.search(t):
            j = None if ARABIC_LETTER.search(t) else exact(e_core[i], f_core, f_keep)
            if j is not None:
                n_exact += 1
            elif fuzzy and (j := fuzzy_latin(i)) is not None:
                n_fuzzy += 1
            else:
                return None
            e_keep[i] = f_keep[j] = False
    for i, t in enumerate(ft):                       # Arabic in Franco
        if f_keep[i] and ARABIC_LETTER.search(t):
            j = None if LATIN_LETTER.search(t) else exact(f_core[i], e_core, e_keep)
            if j is not None:
                n_exact += 1
            elif fuzzy and (j := fuzzy_arabic(i)) is not None:
                n_fuzzy += 1
            else:
                return None
            f_keep[i] = e_keep[j] = False
    f2 = " ".join(t for t, k in zip(ft, f_keep) if k)
    e2 = " ".join(t for t, k in zip(et, e_keep) if k)
    if not LATIN_LETTER.search(f2) or not ARABIC_LETTER.search(e2):
        return None                                  # nothing real left, e.g. just "-"
    if LATIN_LETTER.search(e2) or ARABIC_LETTER.search(f2):
        return None
    return f2, e2, n_exact, n_fuzzy


def nonempty_lines(text):
    return [l for l in text.split("\n") if l.strip()]


def split_long(f, e, max_len):
    """Split a long pair at sentence ends; keep the split only if both sides
    give the same number of sentences. Returns a list of (franco, egyptian)."""
    if len(f) <= max_len:
        return [(f, e)]
    fs, es = SENT_END_FRANCO.split(f), SENT_END_EGYPTIAN.split(e)
    if len(fs) == len(es) and len(fs) > 1:
        return list(zip(fs, es))
    return [(f, e)]


def assign_splits(path, val_frac, test_frac, seed):
    ids = pd.read_csv(path, usecols=["ID"], dtype=str, encoding="utf-8-sig")["ID"].tolist()
    n_val, n_test = round(len(ids) * val_frac), round(len(ids) * test_frac)
    rng = random.Random(seed)
    ids = sorted(ids)
    rng.shuffle(ids)
    return {"validation": set(ids[:n_val]),
            "test": set(ids[n_val:n_val + n_test]),
            "train": set(ids[n_val + n_test:])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/processed/step1_clean.csv")
    ap.add_argument("--outdir", default="data/processed")
    ap.add_argument("--val_frac", type=float, default=0.2, help="share of articles in validation")
    ap.add_argument("--test_frac", type=float, default=0.2, help="share of articles in test")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_len", type=int, default=300,
                    help="train lines longer than this are split at sentence ends")
    ap.add_argument("--hard_max_len", type=int, default=512,
                    help="train lines still longer than this are dropped")
    ap.add_argument("--min_ratio", type=float, default=0.6)
    ap.add_argument("--max_ratio", type=float, default=1.1)
    ap.add_argument("--ratio_min_chars", type=int, default=20,
                    help="length-ratio filter only for lines at least this long")
    ap.add_argument("--word_min_sim", type=float, default=0.7,
                    help="foreign words: min similarity (0-1) to accept a non-exact partner")
    ap.add_argument("--word_max_dist", type=int, default=1,
                    help="foreign words: use an absolute limit instead, e.g. 1 = at most one "
                         "letter different (default). Use -1 to switch to --word_min_sim instead")
    ap.add_argument("--align_min_sim", type=float, default=0.6,
                    help="min skeleton similarity to keep a line aligned in a mismatched article")
    ap.add_argument("--min_line_sim", type=float, default=0.3,
                    help="train only: drop pairs whose skeleton similarity is below this")
    ap.add_argument("--exact_only", action="store_true",
                    help="foreign words: exact matches only (the old behaviour)")
    args = ap.parse_args()

    os.makedirs(os.path.join(args.outdir, "splits"), exist_ok=True)
    splits = assign_splits(args.input, args.val_frac, args.test_frac, args.seed)
    for name, ids in splits.items():
        with open(os.path.join(args.outdir, "splits", f"{name}_ids.txt"), "w") as fh:
            fh.write("\n".join(sorted(ids)) + "\n")
    split_of = {i: name for name, ids in splits.items() for i in ids}

    report = {"articles": {k: len(v) for k, v in splits.items()},
              "articles_line_count_mismatch": Counter(),
              "pairs_kept": Counter(), "pairs_dropped": Counter(),
              "pairs_recovered_by_alignment": Counter(),
              "lines_fixed_by_word_removal": Counter(),
              "word_pairs_removed_exact": Counter(), "word_pairs_removed_similar": Counter(),
              "train_long_lines_split": 0}

    files, writers = {}, {}
    for name in ["train", "validation", "test"]:
        files[name] = open(os.path.join(args.outdir, f"{name}.csv"), "w", encoding="utf-8", newline="")
        writers[name] = csv.writer(files[name], quoting=csv.QUOTE_ALL)
        writers[name].writerow(["doc_id", "line_no", "Franco", "Egyptian"])
    for name in ["validation", "test"]:
        files[name + "_docs"] = open(os.path.join(args.outdir, f"{name}_docs.csv"), "w", encoding="utf-8", newline="")
        writers[name + "_docs"] = csv.writer(files[name + "_docs"], quoting=csv.QUOTE_ALL)
        writers[name + "_docs"].writerow(["ID", "Franco", "Egyptian"])
    files["drop"] = open(os.path.join(args.outdir, "dropped_lines.csv"), "w", encoding="utf-8", newline="")
    writers["drop"] = csv.writer(files["drop"], quoting=csv.QUOTE_ALL)
    writers["drop"].writerow(["split", "doc_id", "line_no", "Franco", "Egyptian", "reason"])

    def drop(split, doc, ln, f, e, reason):
        report["pairs_dropped"][f"{split}:{reason}"] += 1
        writers["drop"].writerow([split, doc, ln, f, e, reason])

    rows = 0
    for chunk in pd.read_csv(args.input, dtype=str, encoding="utf-8-sig",
                             keep_default_na=False, chunksize=50_000):
        for doc, F, E in zip(chunk["ID"], chunk["Franco"], chunk["Egyptian"]):
            rows += 1
            split = split_of[doc]
            if split != "train":   # keep whole articles for document-level scoring
                writers[split + "_docs"].writerow([doc, F, E])
            fl, el = nonempty_lines(F), nonempty_lines(E)
            if len(fl) == len(el):
                pairs = [(str(ln), f, e) for ln, (f, e) in enumerate(zip(fl, el))]
            else:
                # Different line counts: align by similarity instead of by index.
                report["articles_line_count_mismatch"][split] += 1
                pairs = []
                for k, (f, e, sim) in enumerate(align_lines(fl, el)):
                    ratio = len(e) / max(1, len(f))
                    if sim >= args.align_min_sim and 0.5 <= ratio <= 1.3:
                        pairs.append((f"a{k}", f, e))
                        report["pairs_recovered_by_alignment"][split] += 1
                    else:
                        drop(split, doc, f"a{k}", f, e, "alignment_not_confident")
            for ln, f, e in pairs:
                # TA notes 2 and 3: all splits
                fixed = remove_foreign_word_pairs(f, e, fuzzy=not args.exact_only, min_sim=args.word_min_sim,
                                                  max_dist=None if args.word_max_dist < 0 else args.word_max_dist)
                if fixed is None:
                    reason = "arabic_in_franco" if ARABIC_LETTER.search(f) else "latin_in_target"
                    drop(split, doc, ln, f, e, reason + "_no_match"); continue
                f, e, n_exact, n_fuzzy = fixed
                if n_exact or n_fuzzy:
                    report["lines_fixed_by_word_removal"][split] += 1
                    report["word_pairs_removed_exact"][split] += n_exact
                    report["word_pairs_removed_similar"][split] += n_fuzzy
                if split != "train":
                    writers[split].writerow([doc, ln, f, e])
                    report["pairs_kept"][split] += 1
                    continue
                # training-only filters
                pieces = split_long(f, e, args.max_len)
                report["train_long_lines_split"] += len(pieces) > 1
                for k, (fp, ep) in enumerate(pieces):
                    line_id = f"{ln}.{k}" if len(pieces) > 1 else str(ln)
                    if len(fp) > args.hard_max_len or len(ep) > args.hard_max_len:
                        drop(split, doc, line_id, fp, ep, "too_long"); continue
                    if len(fp) >= args.ratio_min_chars:
                        ratio = len(ep) / len(fp)
                        if not args.min_ratio <= ratio <= args.max_ratio:
                            drop(split, doc, line_id, fp, ep, "length_ratio"); continue
                        if line_sim(fp, ep) < args.min_line_sim:
                            drop(split, doc, line_id, fp, ep, "low_similarity"); continue
                    writers["train"].writerow([doc, line_id, fp, ep])
                    report["pairs_kept"]["train"] += 1
        print(f"  processed {rows:,} articles, train pairs so far {report['pairs_kept']['train']:,}")

    for fh in files.values():
        fh.close()
    report = {k: dict(v) if isinstance(v, Counter) else v for k, v in report.items()}
    with open(os.path.join(args.outdir, "split_report.json"), "w") as fr:
        json.dump(report, fr, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
