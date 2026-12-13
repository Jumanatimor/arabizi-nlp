"""Apply the chosen source normalization and build the shared character vocabularies.

Reads configs/normalize.json (chosen by src/ablate_normalize.py) and writes:
    data/train_norm.csv, data/dev_norm.csv, data/test_internal_norm.csv
        ID, line_no, Franco_norm, Egyptian   (Egyptian = target, NOT normalized)
    data/vocab_src.json, data/vocab_tgt.json
        {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3, <chars by frequency>...}
        built from TRAIN ONLY; characters seen fewer than --min_freq times map to <unk>.
        An existing vocabulary is KEPT, because trained models only load with the vocabulary they were trained
        with. Pass --rebuild_vocab to replace it (then every model must be retrained).
    data/vocab_report.json   sizes, coverage, <unk> rate on dev
All later models (LSTM, Transformer, ensemble) must use these files.

Usage:  python src/finalize_preprocessing.py --min_freq 3
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from normalize import load_config, normalize_franco  # noqa: E402

SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]


def write_norm(split, cfg, count_src=None, count_tgt=None):
    src = os.path.join(ROOT, "data", f"{split}.csv")
    dst = os.path.join(ROOT, "data", f"{split}_norm.csv")
    n = 0
    with open(dst, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, quoting=csv.QUOTE_ALL)
        w.writerow(["ID", "line_no", "Franco_norm", "Egyptian"])
        for df in pd.read_csv(src, dtype=str, keep_default_na=False, chunksize=300_000,
                              usecols=["ID", "line_no", "Franco", "Egyptian"]):
            for rid, ln, f, e in zip(df.ID, df.line_no, df.Franco, df.Egyptian):
                fn = normalize_franco(f, cfg).replace("\n", " ")
                w.writerow([rid, ln, fn, e])
                if count_src is not None:
                    count_src.update(fn)
                    count_tgt.update(e)
                n += 1
    print(f"  {dst}: {n:,} lines", flush=True)
    return dst


def make_vocab(counter, min_freq):
    vocab = {t: i for i, t in enumerate(SPECIALS)}
    for ch, c in counter.most_common():
        if c >= min_freq and ch not in vocab:
            vocab[ch] = len(vocab)
    return vocab


def unk_rate(path, col, vocab):
    unk = tot = 0
    for df in pd.read_csv(path, dtype=str, keep_default_na=False, usecols=[col], chunksize=300_000):
        for s in df[col]:
            tot += len(s)
            unk += sum(ch not in vocab for ch in s)
    return unk, tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "normalize.json"))
    ap.add_argument("--min_freq", type=int, default=3)
    ap.add_argument("--rebuild_vocab", action="store_true", help="replace data/vocab_*.json (old models stop loading)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    cs, ct = Counter(), Counter()
    train_norm = write_norm("train", cfg, cs, ct)
    dev_norm = write_norm("dev", cfg)
    write_norm("test_internal", cfg)
    paths = [os.path.join(ROOT, "data", name) for name in ["vocab_src.json", "vocab_tgt.json"]]
    if not args.rebuild_vocab and all(os.path.exists(p) for p in paths):
        vs, vt = (json.load(open(p, encoding="utf-8")) for p in paths)
        print("keeping the existing vocabularies")
    else:
        vs, vt = make_vocab(cs, args.min_freq), make_vocab(ct, args.min_freq)
        for p, v in zip(paths, [vs, vt]):
            with open(p, "w", encoding="utf-8") as fh:
                json.dump(v, fh, ensure_ascii=False, indent=0)
    u_s, t_s = unk_rate(dev_norm, "Franco_norm", vs)
    u_t, t_t = unk_rate(dev_norm, "Egyptian", vt)
    rep = {"min_freq": args.min_freq, "config": cfg,
           "src_vocab_size": len(vs), "tgt_vocab_size": len(vt),
           "src_distinct_chars_in_train": len(cs), "tgt_distinct_chars_in_train": len(ct),
           "train_src_char_coverage": round(sum(c for ch, c in cs.items() if ch in vs) / sum(cs.values()), 6),
           "train_tgt_char_coverage": round(sum(c for ch, c in ct.items() if ch in vt) / sum(ct.values()), 6),
           "dev_src_unk_rate": u_s / max(1, t_s), "dev_tgt_unk_rate": u_t / max(1, t_t),
           "dev_src_unk_chars": u_s, "dev_tgt_unk_chars": u_t}
    with open(os.path.join(ROOT, "data", "vocab_report.json"), "w", encoding="utf-8") as fh:
        json.dump(rep, fh, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in rep.items() if k != "config"}, indent=2))


if __name__ == "__main__":
    main()
