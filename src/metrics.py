"""Evaluation metrics: CER, WER, exact match (+ bootstrap confidence interval).

Conventions (used by every experiment in this project):
  * CER is a CORPUS-level rate: the sum of character-level Levenshtein distances
    over all (prediction, reference) pairs, divided by the total number of
    reference characters.  It is NOT the mean of per-sentence CERs, so long
    references weigh more, exactly like the official scorer is expected to.
        CER = sum_i lev_char(pred_i, ref_i) / sum_i len(ref_i)
  * WER is the same formula on whitespace tokens (str.split()).
        WER = sum_i lev_tok(pred_i, ref_i) / sum_i len(ref_i.split())
  * Exact match = % of predictions identical to the reference (string equality).
  * Predictions are always scored against the RAW reference text as stored in
    the split files; no normalization is applied here.  Newlines count as
    characters, so article-level scoring also penalises broken line structure.

`rapidfuzz` is used when installed (C++ speed); otherwise a pure-Python
dynamic-programming fallback gives identical numbers.
"""
from __future__ import annotations

import random
from typing import Iterable, Sequence

try:
    from rapidfuzz.distance import Levenshtein as _RFLev
except ImportError:  # pragma: no cover
    _RFLev = None


def _lev_python(a: Sequence, b: Sequence) -> int:
    """Plain Levenshtein distance (unit costs) for strings or token lists."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def levenshtein(a: Sequence, b: Sequence) -> int:
    """Edit distance between two strings (characters) or two token lists."""
    if _RFLev is not None:
        return _RFLev.distance(a, b)
    return _lev_python(a, b)


def _pairs(preds: Iterable[str], refs: Iterable[str]):
    preds, refs = list(preds), list(refs)
    if len(preds) != len(refs):
        raise ValueError(f"{len(preds)} predictions vs {len(refs)} references")
    return [("" if p is None else str(p)) for p in preds], [("" if r is None else str(r)) for r in refs]


def char_errors(preds, refs):
    """Per-item (edit distance, reference length) at character level."""
    preds, refs = _pairs(preds, refs)
    return [(levenshtein(p, r), len(r)) for p, r in zip(preds, refs)]


def word_errors(preds, refs):
    """Per-item (edit distance, reference length) at whitespace-token level."""
    preds, refs = _pairs(preds, refs)
    out = []
    for p, r in zip(preds, refs):
        pt, rt = p.split(), r.split()
        out.append((levenshtein(pt, rt), len(rt)))
    return out


def cer(preds, refs) -> float:
    """Corpus CER = total char edit distance / total reference chars."""
    e = char_errors(preds, refs)
    return sum(d for d, _ in e) / max(1, sum(n for _, n in e))


def wer(preds, refs) -> float:
    """Corpus WER = total token edit distance / total reference tokens."""
    e = word_errors(preds, refs)
    return sum(d for d, _ in e) / max(1, sum(n for _, n in e))


def exact_match(preds, refs) -> float:
    """Percentage (0-100) of predictions exactly equal to their reference."""
    preds, refs = _pairs(preds, refs)
    return 100.0 * sum(p == r for p, r in zip(preds, refs)) / max(1, len(refs))


def bootstrap_ci(errors, n_boot: int = 1000, alpha: float = 0.05, seed: int = 42):
    """95% CI of a corpus rate by resampling ITEMS (e.g. articles) with replacement.
    `errors` is the list returned by char_errors / word_errors."""
    rng = random.Random(seed)
    n = len(errors)
    stats = []
    for _ in range(n_boot):
        d = t = 0
        for _ in range(n):
            a, b = errors[rng.randrange(n)]
            d += a
            t += b
        stats.append(d / max(1, t))
    stats.sort()
    return stats[int(alpha / 2 * n_boot)], stats[int((1 - alpha / 2) * n_boot) - 1]


def evaluate(preds, refs, with_ci: bool = False) -> dict:
    """All metrics in one dict: cer, wer, em (percent), n, and optionally cer_ci95."""
    ce, we = char_errors(preds, refs), word_errors(preds, refs)
    res = {
        "cer": sum(d for d, _ in ce) / max(1, sum(n for _, n in ce)),
        "wer": sum(d for d, _ in we) / max(1, sum(n for _, n in we)),
        "em": exact_match(preds, refs),
        "n": len(ce),
    }
    if with_ci:
        res["cer_ci95"] = bootstrap_ci(ce)
    return res
