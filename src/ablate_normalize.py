"""Ablation of every source-normalization step with the B1/B2 baselines.

For speed every run uses the same fixed 20% of TRAIN articles (int(ID) % 5 == 0, ~1M line pairs)
and the FULL dev set (line level). Each step is switched relative to a reference config;
dev CER change (delta = run - reference) is reported. Negative delta = the step helps.

Usage:  python src/ablate_normalize.py --workers 4
Output: results/ablation_normalize.csv  (+ printed markdown table)
"""
import argparse
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from normalize import DEFAULT_CONFIG, RAW_CONFIG  # noqa: E402

CACHE = os.path.join(ROOT, "data", "processed", "ablation_cache.pkl")

REFERENCE = dict(DEFAULT_CONFIG)          # nfkc, zero-width, emoji, apostrophes, digits, lowercase, squash=2, ...


# Round 2 (after adding the skeleton word-pair filter to the baseline): reference = default + attach_article.
REFERENCE2 = dict(DEFAULT_CONFIG, attach_article=True, attach_clitics=True)


def runs2():
    r = [("reference R2 (default + attach_article + attach_clitics)", {}),
         ("all steps off (raw text)", dict(RAW_CONFIG)),
         ("attach_article OFF", {"attach_article": False}),
         ("attach_clitics OFF", {"attach_clitics": False}),
         ("attach both OFF", {"attach_article": False, "attach_clitics": False}),
         ("unify_apostrophes OFF", {"unify_apostrophes": False}),
         ("squash_repeats 0 (off)", {"squash_repeats": 0}),
         ("squash_repeats 1", {"squash_repeats": 1}),
         ("arabic_in_franco remove", {"arabic_in_franco": "remove"})]
    return [(name, dict(REFERENCE2, **delta)) for name, delta in r]


def runs():
    r = [("reference (default config)", {}),
         ("all steps off (raw text)", dict(RAW_CONFIG)),
         ("nfkc OFF", {"nfkc": False}),
         ("remove_zero_width OFF", {"remove_zero_width": False}),
         ("remove_emoji OFF", {"remove_emoji": False}),
         ("unify_apostrophes OFF", {"unify_apostrophes": False}),
         ("eastern_digits OFF", {"eastern_digits": False}),
         ("lowercase OFF", {"lowercase": False}),
         ("squash_repeats 0 (off)", {"squash_repeats": 0}),
         ("squash_repeats 1", {"squash_repeats": 1}),
         ("punct_spacing separate", {"punct_spacing": "separate"}),
         ("arabic_in_franco remove", {"arabic_in_franco": "remove"}),
         ("whitespace OFF", {"whitespace": False}),
         ("attach_article ON", {"attach_article": True}),
         ("attach_clitics OFF", {"attach_clitics": False}),
         ("attach both OFF", {"attach_article": False, "attach_clitics": False}),
         ("attach_article + attach_clitics ON", {"attach_article": True, "attach_clitics": True})]
    return [(name, dict(REFERENCE, **delta)) for name, delta in r]


def build_cache():
    from baseline import load_lines
    t = time.time()
    train = load_lines(os.path.join(ROOT, "data", "train.csv"), every=5)
    dev = load_lines(os.path.join(ROOT, "data", "dev.csv"))
    with open(CACHE, "wb") as fh:
        pickle.dump({"train": [(f, e) for _, f, e in train], "dev": dev}, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"cache: {len(train):,} train lines, {len(dev):,} dev lines ({time.time()-t:.0f}s)", flush=True)


def one_run(job):
    name, cfg = job
    from baseline import Transliterator, evaluate_system
    with open(CACHE, "rb") as fh:
        d = pickle.load(fh)
    t = time.time()
    m = Transliterator(cfg, use_dict=True, use_context=True, fallback="rules").fit(d["train"])
    out = {"run": name, "config": json.dumps(cfg), "train_lines_equal_tokens_pct":
           round(100 * m.stats["train_lines_equal_tokens"] / m.stats["train_lines"], 2)}
    for sysname, var in [("B1", m.variant(use_context=False)), ("B2", m)]:
        res, _, _ = evaluate_system(var, d["dev"])
        out[f"{sysname}_cer"] = res["cer"]
        out[f"{sysname}_wer"] = res["wer"]
        out[f"{sysname}_em"] = res["em"]
        out[f"{sysname}_oov"] = res["oov_rate"]
    out["seconds"] = round(time.time() - t)
    print(f"  done: {name}  B1 {out['B1_cer']:.5f}  B2 {out['B2_cer']:.5f}  ({out['seconds']}s)", flush=True)
    return out


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--rebuild_cache", action="store_true")
    ap.add_argument("--round", type=int, default=1)
    args = ap.parse_args()
    if args.rebuild_cache or not os.path.exists(CACHE):
        build_cache()
    jobs = runs() if args.round == 1 else runs2()
    with ProcessPoolExecutor(args.workers) as ex:
        rows = list(ex.map(one_run, jobs))
    df = pd.DataFrame(rows)
    ref = df[df.run.str.startswith("reference")].iloc[0]
    for s in ["B1", "B2"]:
        df[f"{s}_delta"] = df[f"{s}_cer"] - ref[f"{s}_cer"]
    path = os.path.join(ROOT, "results", "ablation_normalize.csv" if args.round == 1 else f"ablation_normalize_round{args.round}.csv")
    df.to_csv(path, index=False, encoding="utf-8-sig")
    cols = ["run", "train_lines_equal_tokens_pct", "B1_cer", "B1_delta", "B2_cer", "B2_delta", "B2_wer", "B2_oov"]
    print(df[cols].to_markdown(index=False, floatfmt=".5f"))


if __name__ == "__main__":
    main()
