"""Transliterate new Franco text with trained models (use this for the hidden test set).

Every row of the input gives exactly one row in the output, in the same order. A row may be a single line or a
whole multi-line article: each line is transliterated separately (as in training) and the lines are joined again
with a newline.

Usage (repo root)
    python src/predict.py --text "ana 3ayza aroo7 el gam3a"
    python src/predict.py --input test.csv --output submission.csv --runs bilstm_v1 --beam 3
    python src/predict.py --input test.csv --output submission.csv --runs full_27M wide_v2 --beam 3   # together
    python src/predict.py --input data/dev_articles.csv --output out.csv --runs bilstm_v1 --limit 100 --score

Input   .csv with a Franco column (and normally an ID column), or .txt with one text per line.
Output  .csv with ID and the prediction (--out_col, default "Egyptian"), UTF-8; or .txt for .txt output names.
Models  models/<run>/best.pt, or weights.pt if best.pt is missing (--ckpt to choose).
Several runs, --mode average (default): the models write together, averaging their probabilities at every character
(src/ensemble.py). --mode consensus: for every line, the prediction closest to the other models' predictions is kept (character edit
distance). Ties go to the run named first, so put the best model first. With 2 runs every line is a tie, so
consensus needs at least 3.
--score compares with the Egyptian column, if the input has one (for testing on dev).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from normalize import load_config, normalize_franco  # noqa: E402


def load_model(run: str, ckpt: str, device):
    import torch
    from train_bilstm import build_model, load_vocabs
    folder = os.path.join(ROOT, "models", run)
    names = [ckpt] if ckpt else ["best.pt", "weights.pt"]
    path = next((p for p in (os.path.join(folder, n) for n in names) if os.path.exists(p)), None)
    if path is None:
        raise SystemExit(f"no model file ({' or '.join(names)}) in {folder}")
    ck = torch.load(path, map_location=device, weights_only=False)      # our own checkpoints only
    args = argparse.Namespace(**ck["args"])
    vs, vt = load_vocabs()
    model = build_model(args, vs, vt).to(device)
    model.load_state_dict(ck["model"])
    print(f"loaded {path} (step {ck.get('step', '?')})", flush=True)
    return model, vs, vt, args.max_len


def consensus(candidates: list[str]) -> str:
    """The candidate with the smallest total edit distance to the others; ties -> the first one."""
    from metrics import levenshtein
    if len(candidates) < 3 or len(set(candidates)) == 1:
        return candidates[0]
    return min(candidates, key=lambda a: sum(levenshtein(a, b) for b in candidates))


def predict_lines(lines: list[str], runs: list[str], beam: int = 3, ckpt: str = "", device=None,
                  mode: str = "average", len_pen: float = 1.0, seg_len: int = 0, weights=None,
                  avg: str = "prob", mbr: bool = False) -> list[str]:
    """Normalized Franco lines -> Arabic lines (same length and order)."""
    import torch
    from train_bilstm import transliterate_lines
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    unique = list(dict.fromkeys(l for l in lines if l))                  # repeated lines are decoded once
    if mode == "average" and (len(runs) > 1 or mbr) and unique:
        from ensemble import EnsembleModel
        t0, models = time.time(), []
        for run in runs:
            model, vs, vt, max_len = load_model(run, ckpt, device)
            models.append(model)
        out = transliterate_lines(EnsembleModel(models, weights, avg, mbr), unique, vs, vt, device, seg_len or max_len, beam=beam,
                                  len_pen=len_pen)
        print(f"{' + '.join(runs)}: {len(unique):,} lines in {time.time() - t0:.0f}s on {device.type}, beam {beam}")
        best = dict(zip(unique, out))
        return [best.get(l, "") for l in lines]
    per_run = []
    for run in runs:
        t0 = time.time()
        model, vs, vt, max_len = load_model(run, ckpt, device)
        per_run.append(transliterate_lines(model, unique, vs, vt, device, seg_len or max_len, beam=beam,
                                           len_pen=len_pen) if unique else [])
        print(f"{run}: {len(unique):,} lines in {time.time() - t0:.0f}s on {device.type}, beam {beam}", flush=True)
        del model
    best = {f: consensus(list(c)) for f, *c in zip(unique, *per_run)}
    return [best.get(l, "") for l in lines]


def split_rows(texts: list[str], cfg: dict, keep_blank: bool = False):
    """-> (all normalized lines, number of lines of every row)."""
    lines, counts = [], []
    for text in texts:
        raw = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        if not keep_blank:
            raw = [l for l in raw if l.strip()]
        norm = [normalize_franco(l, cfg).replace("\n", " ") if l.strip() else "" for l in raw]
        lines += norm
        counts.append(len(norm))
    return lines, counts


def predict_texts(texts: list[str], runs: list[str], beam: int = 3, ckpt: str = "", keep_blank: bool = False,
                  mode: str = "average", len_pen: float = 1.0, seg_len: int = 0, weights=None,
                  avg: str = "prob", mbr: bool = False):
    lines, counts = split_rows(texts, load_config(os.path.join(ROOT, "configs", "normalize.json")), keep_blank)
    preds, out, k = predict_lines(lines, runs, beam, ckpt, mode=mode, len_pen=len_pen, seg_len=seg_len,
                                        weights=weights, avg=avg, mbr=mbr), [], 0
    for n in counts:
        out.append("\n".join(preds[k:k + n]))
        k += n
    return out


def find_column(columns, wanted: str):
    return next((c for c in columns if c.strip().lower() == wanted.lower()), None)


def read_input(path: str, col: str, id_col: str, limit: int):
    """-> (ids, franco texts, reference texts or None)"""
    if not path.lower().endswith(".csv"):
        with open(path, encoding="utf-8-sig") as fh:
            texts = fh.read().replace("\r\n", "\n").split("\n")
        if texts and not texts[-1]:
            texts.pop()                                                  # the newline at the end of the file
        texts = texts[:limit or None]
        return [str(i) for i in range(1, len(texts) + 1)], texts, None
    import pandas as pd
    # keep_default_na=False: words such as "null" or "NA" are text, not missing values
    df = pd.read_csv(path, dtype=str, encoding="utf-8-sig", keep_default_na=False, nrows=limit or None)
    c = find_column(df.columns, col)
    if c is None:
        raise SystemExit(f"no column '{col}' in {path}. Columns: {list(df.columns)}. Use --col.")
    i, e = find_column(df.columns, id_col), find_column(df.columns, "Egyptian")
    ids = df[i].tolist() if i else [str(k) for k in range(1, len(df) + 1)]
    if not i:
        print(f"no '{id_col}' column: numbering the rows from 1")
    return ids, df[c].tolist(), df[e].tolist() if e else None


def write_output(path: str, ids, preds, id_col: str, out_col: str):
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        if path.lower().endswith(".csv"):
            w = csv.writer(fh, quoting=csv.QUOTE_ALL)
            w.writerow([id_col, out_col])
            w.writerows(zip(ids, preds))
        else:                                                            # one row = one line
            fh.writelines(p.replace("\n", " ") + "\n" for p in preds)


def report(texts, preds):
    """Things worth a look before submitting."""
    empty = [i for i, (f, p) in enumerate(zip(texts, preds)) if f.strip() and not p.strip()]
    odd = [i for i, (f, p) in enumerate(zip(texts, preds)) if len(f) >= 20 and not 0.4 <= len(p) / len(f) <= 1.3]
    print(f"{len(preds):,} rows. Empty predictions: {len(empty)}. Unusual length (check by eye): {len(odd)}"
          + (f", first rows {[i + 1 for i in odd[:10]]}" if odd else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text", help="transliterate this text and print it")
    ap.add_argument("--input")
    ap.add_argument("--output")
    ap.add_argument("--runs", nargs="+", default=["bilstm_v1"], help="model folder names, best one first")
    ap.add_argument("--mode", choices=["average", "consensus"], default="average", help="how to combine several runs")
    ap.add_argument("--ckpt", default="", help="file name inside the model folder (default best.pt, then weights.pt)")
    ap.add_argument("--beam", type=int, default=3, help="1 = greedy")
    ap.add_argument("--weights", type=float, nargs="+", default=None,
                    help="ensemble: one weight per run, e.g. 1 1 2 (default equal)")
    ap.add_argument("--avg", choices=["prob", "geometric"], default="prob",
                    help="ensemble: average probabilities (default) or log-probabilities")
    ap.add_argument("--mbr", action="store_true",
                    help="beam search: choose the candidate closest to the other candidates (minimum Bayes risk)")
    ap.add_argument("--len_pen", type=float, default=1.0, help="beam search length normalisation exponent")
    ap.add_argument("--seg_len", type=int, default=0, help="cut long lines into pieces of at most this many chars "
                                                           "(default: the model's max_len, 512)")
    ap.add_argument("--col", default="Franco")
    ap.add_argument("--id_col", default="ID")
    ap.add_argument("--out_col", default="Egyptian")
    ap.add_argument("--keep_blank_lines", action="store_true", help="keep empty lines inside a row (default: drop)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N rows (testing)")
    ap.add_argument("--score", action="store_true", help="print CER/WER/EM against the Egyptian column")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.text is not None:
        print(predict_texts([args.text], args.runs, args.beam, args.ckpt, args.keep_blank_lines, args.mode,
                            args.len_pen, args.seg_len, args.weights, args.avg,
                            args.mbr)[0])
        return
    if not args.input or not args.output:
        ap.error("give --text, or both --input and --output")
    if os.path.abspath(args.input) == os.path.abspath(args.output):
        ap.error("--output would overwrite --input")
    ids, texts, refs = read_input(args.input, args.col, args.id_col, args.limit)
    preds = predict_texts(texts, args.runs, args.beam, args.ckpt, args.keep_blank_lines, args.mode, args.len_pen, args.seg_len,
                          args.weights, args.avg, args.mbr)
    if len(preds) != len(ids):
        raise SystemExit(f"internal error: {len(ids)} rows in, {len(preds)} out")
    write_output(args.output, ids, preds, args.id_col, args.out_col)
    report(texts, preds)
    print(f"written to {args.output}")
    if args.score:
        if refs is None:
            print("--score: the input has no Egyptian column")
        else:
            from metrics import evaluate
            print(json.dumps({k: round(v, 5) for k, v in evaluate(preds, refs).items()}))


if __name__ == "__main__":
    main()
