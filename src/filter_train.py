"""Remove training pairs whose Arabic is not a transliteration of the Franco (a rewrite, or a wrong pair).

Score: both sides are turned into consonant skeletons (preprocessing/align.py) and compared with the normalized
Levenshtein similarity, 0 (nothing in common) to 1 (same consonants). It only looks at the data, never at a
model's output, so it can also define a "clean" part of dev without favouring any model.

Only TRAIN is filtered. Dev and test_internal keep every line.

Usage:  python src/filter_train.py --min_sim 0.7      (after finalize_preprocessing.py)
Output: data/train_filtered_norm.csv   same columns as train_norm.csv; train on it with --train_split train_filtered
        data/filter_report.json        how much was removed
"""
import argparse
import csv
import json
import os
import sys

import pandas as pd
from rapidfuzz.distance import Levenshtein

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, "preprocessing"))
from align import arabic_skeleton, franco_skeleton  # noqa: E402

MIN_SIM = 0.7


def pair_similarity(franco: str, egyptian: str) -> float:
    return Levenshtein.normalized_similarity(franco_skeleton(franco), arabic_skeleton(egyptian))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min_sim", type=float, default=MIN_SIM)
    args = ap.parse_args()
    data = os.path.join(ROOT, "data")
    n = kept = chars = chars_kept = 0
    with open(os.path.join(data, "train_filtered_norm.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, quoting=csv.QUOTE_ALL)
        w.writerow(["ID", "line_no", "Franco_norm", "Egyptian"])
        for df in pd.read_csv(os.path.join(data, "train_norm.csv"), dtype=str, keep_default_na=False,
                              chunksize=300_000):
            for rid, ln, f, e in zip(df.ID, df.line_no, df.Franco_norm, df.Egyptian):
                n += 1
                chars += len(e)
                if pair_similarity(f, e) >= args.min_sim:
                    w.writerow([rid, ln, f, e])
                    kept += 1
                    chars_kept += len(e)
            print(f"  {n:,} lines, {kept:,} kept", flush=True)
    rep = {"min_sim": args.min_sim, "lines": n, "lines_kept": kept, "lines_removed_pct": round(100 * (1 - kept / n), 2),
           "target_chars_removed_pct": round(100 * (1 - chars_kept / chars), 2)}
    with open(os.path.join(data, "filter_report.json"), "w", encoding="utf-8") as fh:
        json.dump(rep, fh, indent=2)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
