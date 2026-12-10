"""Tune the B1/B2 learning settings with the FINAL normalization config (configs/normalize.json).
Same protocol as ablate_normalize.py: fixed 20% of train articles, full dev, line level.

Usage:  python src/tune_baseline.py --workers 4
Output: results/tune_baseline.csv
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
CACHE = os.path.join(ROOT, "data", "processed", "ablation_cache.pkl")

SETTINGS = [
    ("filter 0.5, ctx>=3 share>=0.5 (round-2 setting)", dict(pair_filter=True, min_skeleton_sim=0.5, min_ctx_count=3, min_ctx_share=0.5)),
    ("no filter, ctx>=2 share>=0 (round-1 setting)", dict(pair_filter=False, min_ctx_count=2, min_ctx_share=0.0)),
    ("no filter, ctx>=3 share>=0.5", dict(pair_filter=False, min_ctx_count=3, min_ctx_share=0.5)),
    ("filter 0.3, ctx>=2 share>=0", dict(pair_filter=True, min_skeleton_sim=0.3, min_ctx_count=2, min_ctx_share=0.0)),
]


def one(job):
    name, kw = job
    from baseline import Transliterator, evaluate_system
    from normalize import load_config
    cfg = load_config(os.path.join(ROOT, "configs", "normalize.json"))
    with open(CACHE, "rb") as fh:
        d = pickle.load(fh)
    t = time.time()
    m = Transliterator(cfg, use_dict=True, use_context=True, fallback="rules", **kw).fit(d["train"])
    out = {"setting": name, "params": json.dumps(kw)}
    for s, v in [("B1", m.variant(use_context=False)), ("B2", m)]:
        r, _, _ = evaluate_system(v, d["dev"])
        out[f"{s}_cer"], out[f"{s}_wer"], out[f"{s}_em"] = r["cer"], r["wer"], r["em"]
    out["seconds"] = round(time.time() - t)
    print(f"  {name}: B1 {out['B1_cer']:.5f}  B2 {out['B2_cer']:.5f}", flush=True)
    return out


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    with ProcessPoolExecutor(args.workers) as ex:
        rows = list(ex.map(one, SETTINGS))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ROOT, "results", "tune_baseline.csv"), index=False)
    print(df[["setting", "B1_cer", "B2_cer", "B2_wer", "B2_em"]].to_markdown(index=False, floatfmt=".5f"))


if __name__ == "__main__":
    main()
