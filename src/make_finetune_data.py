"""Data for the final, short fine-tuning on CLEAN lines (the competition test set is clean), and a test-like check set.

data/ft_clean_norm.csv  --n_train random train_filtered lines with skeleton similarity >= --min_sim,
                        plus every test_internal line with similarity >= --min_sim. Train on it with --train_split ft_clean.
data/devlike.csv        --articles dev articles whose lines are ALL >= --min_sim, each joined into one line with spaces,
                        like the competition's test.csv (columns ID, Franco, Egyptian). Score with predict.py --score.
Dev is never used for training, so devlike.csv measures the fine-tuning honestly.

Usage:  python src/make_finetune_data.py            (needs data/train_filtered_norm.csv, test_internal_norm.csv, dev_norm.csv)
"""
import argparse
import csv
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from filter_train import pair_similarity  # noqa: E402

DATA = os.path.join(ROOT, "data")
COLS = ["ID", "line_no", "Franco_norm", "Egyptian"]


def read(name, **kw):
    return pd.read_csv(os.path.join(DATA, f"{name}_norm.csv"), dtype=str, keep_default_na=False, **kw)


def clean(df, min_sim):
    sim = np.array([pair_similarity(f, e) for f, e in zip(df.Franco_norm, df.Egyptian)])
    return df[sim >= min_sim]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n_train", type=int, default=1_000_000)
    ap.add_argument("--min_sim", type=float, default=0.85)
    ap.add_argument("--articles", type=int, default=500)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--train_lines", type=int, default=5_060_878, help="lines in train_filtered (sets the sample rate)")
    ap.add_argument("--only_devlike", action="store_true", help="only make devlike.csv")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    # devlike: whole clean dev articles, one line each
    dev = read("dev")
    dev["sim"] = [pair_similarity(f, e) for f, e in zip(dev.Franco_norm, dev.Egyptian)]
    dev["ln"] = dev.line_no.str.lstrip("a").astype(int)
    # articles whose lines needed re-alignment (line_no "a3") are left out: the test articles are clean
    g = dev.assign(realigned=dev.line_no.str.startswith("a")).groupby("ID")
    ok = (g.sim.min() >= args.min_sim) & ~g.realigned.any()
    ids = ok[ok].index.to_numpy()
    ids = rng.choice(ids, size=min(args.articles, len(ids)), replace=False)
    art = dev[dev.ID.isin(set(ids))].sort_values(["ID", "ln"]).groupby("ID", sort=False)
    out = pd.DataFrame({"Franco": art.Franco_norm.agg(" ".join), "Egyptian": art.Egyptian.agg(" ".join)}).reset_index()
    out.to_csv(os.path.join(DATA, "devlike.csv"), index=False, quoting=csv.QUOTE_ALL)
    print(f"devlike.csv: {len(out)} of {len(ok)} dev articles are fully clean; {out.Franco.str.len().sum():,} chars")
    if args.only_devlike:
        return

    # ft_clean: a random clean part of train + clean test_internal
    p = min(1.0, 1.3 * args.n_train / args.train_lines / 0.8)       # about 80% of lines pass min_sim 0.85
    parts, n = [], 0
    for df in read("train_filtered", chunksize=500_000):
        parts.append(clean(df[rng.random(len(df)) < p], args.min_sim))
        n += len(parts[-1])
        print(f"  train: {n:,} clean lines so far", flush=True)
    train = pd.concat(parts)
    train = train.iloc[rng.permutation(len(train))[:args.n_train]]
    ti = clean(read("test_internal"), args.min_sim)
    ft = pd.concat([train, ti])[COLS]
    ft.iloc[rng.permutation(len(ft))].to_csv(os.path.join(DATA, "ft_clean_norm.csv"), index=False, quoting=csv.QUOTE_ALL)
    print(f"ft_clean_norm.csv: {len(train):,} train + {len(ti):,} test_internal lines")


if __name__ == "__main__":
    main()
