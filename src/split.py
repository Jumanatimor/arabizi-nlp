"""Fixed train / dev / test_internal split by ARTICLE (dataset row ID), seed 42.

Every future experiment uses this split. All lines of one article land in the
same split, so near-duplicate lines from one article cannot leak.

Input : data/processed/clean_lines.csv   (from src/build_clean.py)
        data/dataset.csv                 (only to copy the raw articles of dev/test)
Output:
    data/splits/{train,dev,test_internal}_ids.txt      article IDs (share these)
    data/train.csv, data/dev.csv, data/test_internal.csv
        line level: ID, line_no, aligned, Franco, Egyptian, Franco_raw, Egyptian_raw
        (Franco/Egyptian = cleaned per the team decisions, *not* normalized;
         *_raw = the same line before emoji / foreign-word / digit cleaning)
    data/dev_articles.csv, data/test_internal_articles.csv
        article level: ID, Franco, Egyptian (= clean lines joined by "\\n"),
                       Franco_raw, Egyptian_raw (= the untouched dataset.csv cells)
    data/splits/split_report.json  sizes + leakage estimate

Usage:  python src/split.py --n_dev 10000 --n_test 10000 --seed 42
"""
import argparse
import csv
import hashlib
import json
import os
import random
from collections import defaultdict

import pandas as pd

COLS = ["ID", "line_no", "aligned", "Franco", "Egyptian", "Franco_raw", "Egyptian_raw"]


def h(s):
    return hashlib.md5(s.strip().lower().encode("utf-8")).digest()[:8]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", default="data/processed/clean_lines.csv")
    ap.add_argument("--raw", default="data/dataset.csv")
    ap.add_argument("--outdir", default="data")
    ap.add_argument("--n_dev", type=int, default=10_000)
    ap.add_argument("--n_test", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--chunksize", type=int, default=300_000)
    args = ap.parse_args()
    sp_dir = os.path.join(args.outdir, "splits")
    os.makedirs(sp_dir, exist_ok=True)

    # 1. article IDs present in the clean data (rows with >=1 surviving line)
    ids = set()
    for df in pd.read_csv(args.clean, dtype=str, keep_default_na=False, usecols=["ID"], chunksize=2_000_000):
        ids.update(df["ID"].unique())
    ids = sorted(ids, key=int)
    rng = random.Random(args.seed)
    rng.shuffle(ids)
    split_of = {}
    for i in ids[:args.n_dev]:
        split_of[i] = "dev"
    for i in ids[args.n_dev:args.n_dev + args.n_test]:
        split_of[i] = "test_internal"
    for i in ids[args.n_dev + args.n_test:]:
        split_of[i] = "train"
    for name in ["train", "dev", "test_internal"]:
        with open(os.path.join(sp_dir, f"{name}_ids.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(sorted((i for i, s in split_of.items() if s == name), key=int)) + "\n")

    # 2. line files (streamed) + collect dev/test lines for article files and leakage
    fh = {s: open(os.path.join(args.outdir, f"{s}.csv"), "w", encoding="utf-8", newline="")
          for s in ["train", "dev", "test_internal"]}
    w = {s: csv.writer(f, quoting=csv.QUOTE_ALL) for s, f in fh.items()}
    for s in w:
        w[s].writerow(COLS)
    n_lines = defaultdict(int)
    train_hashes = set()
    held_lines = {"dev": defaultdict(list), "test_internal": defaultdict(list)}
    for df in pd.read_csv(args.clean, dtype=str, keep_default_na=False, chunksize=args.chunksize):
        for row in df[COLS].itertuples(index=False):
            s = split_of[row.ID]
            w[s].writerow(row)
            n_lines[s] += 1
            if s == "train":
                train_hashes.add(h(row.Franco))
            else:
                held_lines[s][row.ID].append((row.Franco, row.Egyptian))
    for f in fh.values():
        f.close()

    # 3. leakage: held-out Franco lines that also occur (case-insensitive, exact) in train
    leak = {}
    for s, arts in held_lines.items():
        lines = [f for a in arts.values() for f, _ in a]
        hit = sum(h(f) in train_hashes for f in lines)
        long_hit = sum(h(f) in train_hashes for f in lines if len(f.split()) >= 5)
        n_long = sum(len(f.split()) >= 5 for f in lines)
        leak[s] = {"lines": len(lines), "lines_seen_in_train": hit, "pct": round(100 * hit / max(1, len(lines)), 2),
                   "lines_5plus_words_seen_in_train": long_hit,
                   "pct_5plus_words": round(100 * long_hit / max(1, n_long), 2)}

    # 4. article files for dev / test_internal (clean joined + raw cells from dataset.csv)
    raw = {}
    wanted = set(held_lines["dev"]) | set(held_lines["test_internal"])
    for df in pd.read_csv(args.raw, dtype=str, encoding="utf-8-sig", keep_default_na=False, chunksize=50_000):
        for rid, f, e in zip(df["ID"], df["Franco"], df["Egyptian"]):
            if rid in wanted:
                raw[rid] = (f, e)
    for s, arts in held_lines.items():
        with open(os.path.join(args.outdir, f"{s}_articles.csv"), "w", encoding="utf-8", newline="") as f:
            wa = csv.writer(f, quoting=csv.QUOTE_ALL)
            wa.writerow(["ID", "Franco", "Egyptian", "Franco_raw", "Egyptian_raw"])
            for rid in sorted(arts, key=int):
                lines = arts[rid]
                wa.writerow([rid, "\n".join(x for x, _ in lines), "\n".join(y for _, y in lines), *raw[rid]])

    report = {"seed": args.seed, "articles": {s: sum(v == s for v in split_of.values()) for s in fh},
              "lines": dict(n_lines), "leakage_exact_franco_line_in_train": leak}
    with open(os.path.join(sp_dir, "split_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
