"""Noise clusters that remain AFTER build_clean.py (TA note 6: find special cases,
cluster them, measure how much of the data each cluster covers).

Works on a deterministic 1-in-N sample of data/processed/clean_lines.csv.
Writes results/eda/noise_clusters.csv and results/eda/noise_cluster_examples.md.

Usage:  python src/analyze_clean.py --every 10
"""
import argparse
import os
import re
import sys
from collections import Counter, defaultdict

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "preprocessing"))
from align import line_sim  # noqa: E402
from charsets import RE_LAUGH_FRANCO, RE_NUMBER_TOKEN, RE_REPEAT3, RE_URL  # noqa: E402

ARABIZI_DIGIT_IN_WORD = re.compile(r"[a-z][2356789]|[2356789][a-z]", re.I)
MSA_STYLE_TOKEN = re.compile(r"^(?:al|wal|bal|lil|fal)[a-z']{2,}$", re.I)       # al- article (Egyptian Franco uses el-)
REPEAT_LETTER = re.compile(r"([a-z])\1{2,}", re.I)          # elongation: 3+ same letter
CAMEL_INSIDE = re.compile(r"[a-z][A-Z]")                                         # Buckwalter-like alHmD, 'arbaE
CODE_LIKE = re.compile(r"[{}<>]|==|=\S|\w+\(\)|\w+\.\w+\(")


def clusters_of(f, e, sim, ratio):
    toks = f.split()
    n = max(1, len(toks))
    out = []
    if sim < 0.3:
        out.append("low skeleton similarity (<0.3): target likely not a transliteration")
    if ratio < 0.5 or ratio > 1.3:
        out.append("length ratio outside 0.5-1.3")
    msa = sum(bool(MSA_STYLE_TOKEN.match(t)) for t in toks)
    els = sum(t.lower().startswith(("el", "el-")) for t in toks)
    if (msa >= 2 and msa > els) or CAMEL_INSIDE.search(f):
        out.append("MSA/Buckwalter-style romanization (al-, alHmD)")
    if len(toks) >= 4 and not ARABIZI_DIGIT_IN_WORD.search(f) and not re.search(r"[3725]", f):
        out.append("no Arabizi digit letters at all (>=4 words) [informational, not noise]")
    if sum(bool(RE_NUMBER_TOKEN.match(t)) for t in toks) / n > 0.5:
        out.append("mostly numbers")
    if RE_URL.search(f):
        out.append("URL / e-mail")
    if RE_LAUGH_FRANCO.search(f):
        out.append("laughter (haha/hhhh)")
    if any(REPEAT_LETTER.search(t) for t in toks):
        out.append("letter repeated 3+ (elongation)")
    if CODE_LIKE.search(f):
        out.append("code / formula-like symbols")
    if len(f) > 1000:
        out.append("very long line (>1000 chars)")
    if len(toks) <= 2:
        out.append("very short line (<=2 words)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/processed/clean_lines.csv")
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--outdir", default="results/eda")
    args = ap.parse_args()
    cnt, chars, ex = Counter(), Counter(), defaultdict(list)
    n = tot_chars = 0
    k = 0
    for df in pd.read_csv(args.input, dtype=str, encoding="utf-8", keep_default_na=False, chunksize=200_000,
                          usecols=["ID", "line_no", "Franco", "Egyptian"]):
        for rid, ln, f, e in zip(df.ID, df.line_no, df.Franco, df.Egyptian):
            k += 1
            if k % args.every:
                continue
            n += 1
            tot_chars += len(e)
            sim = line_sim(f, e)
            ratio = len(e) / max(1, len(f))
            cl = clusters_of(f, e, sim, ratio)
            for c in cl:
                cnt[c] += 1
                chars[c] += len(e)
                if len(ex[c]) < 8 and len(f) < 220:
                    ex[c].append((rid, ln, f, e))
            if not cl:
                cnt["(clean: no cluster)"] += 1
                chars["(clean: no cluster)"] += len(e)
    tab = pd.DataFrame({"lines": cnt, "target_chars": chars})
    tab["% lines"] = (100 * tab["lines"] / n).round(2)
    tab["% target chars"] = (100 * tab["target_chars"] / tot_chars).round(2)
    tab = tab.sort_values("lines", ascending=False)
    os.makedirs(args.outdir, exist_ok=True)
    tab.to_csv(os.path.join(args.outdir, "noise_clusters.csv"), encoding="utf-8-sig")
    with open(os.path.join(args.outdir, "noise_cluster_examples.md"), "w", encoding="utf-8") as fh:
        fh.write(f"# Noise clusters after cleaning (1-in-{args.every} sample, {n:,} lines)\n\n")
        fh.write(tab.to_markdown() + "\n")
        for c, lst in ex.items():
            fh.write(f"\n## {c}\n\n")
            for rid, ln, f, e in lst:
                fh.write(f"- `{rid}:{ln}`  \n  F: {f}  \n  E: {e}\n")
    print(f"sampled lines: {n:,}")
    print(tab.to_string())


if __name__ == "__main__":
    main()
