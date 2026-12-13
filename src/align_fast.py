"""Faster drop-in for preprocessing/align.py::align_lines (identical output).

The original recomputes the bigram counts of every candidate span for every DP
cell. Spans are at most 3 lines long, so we cache the bigram counts per span
(side, start, end) and compute Dice from the cached dicts. The DP, moves,
band and scores are copied unchanged; tests/test_align_fast.py checks that both
versions return the same links.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "preprocessing"))
from align import arabic_skeleton, franco_skeleton  # noqa: E402


def _bigram_counts(s):
    grams = [s[i:i + 2] for i in range(len(s) - 1)] if len(s) > 1 else [s]
    d = {}
    for g in grams:
        d[g] = d.get(g, 0) + 1
    return d, len(grams)


def _dice_cached(a, b, ca, cb):
    if not a or not b:
        return 0.0
    (ba, na), (bb, nb) = ca, cb
    if len(ba) > len(bb):
        ba, bb = bb, ba
    common = sum(min(v, bb.get(g, 0)) for g, v in ba.items())
    return 2 * common / (na + nb)


def align_lines(fl, el, skip_penalty=0.0, band=6, min_link=0.5, merge_penalty=0.05):
    """Same contract as preprocessing.align.align_lines: list of (franco, arabic, similarity)."""
    n, m = len(fl), len(el)
    fs = [franco_skeleton(x) for x in fl]
    es = [arabic_skeleton(x) for x in el]
    fcache, ecache = {}, {}

    def span(cache, sk, a, b):
        key = (a, b)
        if key not in cache:
            s = "".join(sk[a:b])
            cache[key] = (s, _bigram_counts(s))
        return cache[key]

    def dice_span(i, ni, j, nj):
        fsk, fc = span(fcache, fs, i, ni)
        esk, ec = span(ecache, es, j, nj)
        return _dice_cached(fsk, esk, fc, ec)

    NEG = float("-inf")
    best = [[NEG] * (m + 1) for _ in range(n + 1)]
    back = [[None] * (m + 1) for _ in range(n + 1)]
    best[0][0] = 0.0
    moves = [(1, 1), (1, 2), (2, 1), (1, 3), (3, 1), (1, 0), (0, 1)]
    width = band + abs(n - m)
    for i in range(n + 1):
        centre = i * m / max(1, n)
        for j in range(max(0, int(centre - width)), min(m, int(centre + width)) + 1):
            if best[i][j] == NEG:
                continue
            for di, dj in moves:
                ni, nj = i + di, j + dj
                if ni > n or nj > m:
                    continue
                if di == 0 or dj == 0:
                    score = -skip_penalty
                else:
                    # weight by lines covered on BOTH sides: max(di, dj) counted merges double, so 2-1/1-2
                    # merges beat correct 1-1 links. Links below min_link score worse than skipping.
                    score = (dice_span(i, ni, j, nj) - min_link) * (di + dj) / 2 - merge_penalty * (di + dj - 2)
                if best[i][j] + score > best[ni][nj]:
                    best[ni][nj] = best[i][j] + score
                    back[ni][nj] = (i, j)
    links, i, j = [], n, m
    while (i, j) != (0, 0):
        pi, pj = back[i][j]
        if i > pi and j > pj:
            links.append((" ".join(fl[pi:i]), " ".join(el[pj:j]), dice_span(pi, i, pj, j)))
        i, j = pi, pj
    return links[::-1]
