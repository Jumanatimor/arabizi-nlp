"""
Similarity between Franco and Arabic text, used by split.py to
  (a) align lines when the two sides of an article have different line counts,
  (b) catch badly aligned line pairs,
  (c) find the partner of a noisy word (feيروس -> فيروس) when there is no exact match.

Idea: turn both sides into the same "consonant skeleton" alphabet, then compare.
Vowels are dropped because Franco and Arabic write them very differently
(Franco "3ayza" vs Arabic "عايزة"), but consonants line up well:

    3ayza  -> E Z         عايزة -> E Z
    feyrus -> F R S       فيروس -> F R S
    7'ames -> X M S       خامس  -> X M S

Letters that Egyptians often mix up share one class (ص/س -> S, ط/ت -> T, ...).
This is a rough tool for alignment only; it is never used as a model.
"""
import re

# --- Franco -> skeleton ------------------------------------------------------
# Longest patterns first. Vowels (a e i o u) and w/y (often vowels) are dropped.
FRANCO_PATTERNS = [
    ("7'", "X"), ("3'", "G"), ("'6", "Z"), ("6'", "Z"), ("9'", "D"),
    ("sh", "C"), ("ch", "C"), ("kh", "X"), ("gh", "G"), ("th", "T"), ("dh", "D"),
    ("2", ""), ("3", "E"), ("5", "X"), ("6", "T"), ("7", "H"), ("8", "Q"), ("9", "S"),
    ("b", "B"), ("p", "B"), ("t", "T"), ("g", "J"), ("j", "J"), ("h", "H"),
    ("d", "D"), ("r", "R"), ("z", "Z"), ("s", "S"), ("c", "K"), ("f", "F"), ("v", "F"),
    ("q", "Q"), ("k", "K"), ("l", "L"), ("m", "M"), ("n", "N"), ("x", "KS"),
]
FRANCO_RE = re.compile("|".join(re.escape(p) for p, _ in FRANCO_PATTERNS))
FRANCO_MAP = dict(FRANCO_PATTERNS)

# --- Arabic -> skeleton -------------------------------------------------------
# Long vowels, hamza forms and ta marbuta are dropped (Franco writes them as vowels).
ARABIC_MAP = {
    "ب": "B", "پ": "B", "ت": "T", "ط": "T", "ث": "T", "ج": "J", "چ": "J",
    "ح": "H", "ه": "H", "خ": "X", "د": "D", "ض": "D", "ذ": "D", "ر": "R",
    "ز": "Z", "ظ": "Z", "س": "S", "ص": "S", "ش": "C", "ع": "E", "غ": "G",
    "ف": "F", "ڤ": "F", "ق": "Q", "ك": "K", "گ": "J", "ل": "L", "م": "M", "ن": "N",
}


def franco_skeleton(text):
    text = text.lower()
    return "".join(FRANCO_MAP[m.group(0)] for m in FRANCO_RE.finditer(text))


def arabic_skeleton(text):
    return "".join(ARABIC_MAP.get(ch, "") for ch in text)


def mixed_skeleton(token):
    """For tokens like 'feيروس' that mix both scripts."""
    out, buf, buf_is_ar = [], "", None
    for ch in token:
        is_ar = "؀" <= ch <= "ۿ"
        if buf and is_ar != buf_is_ar:
            out.append(arabic_skeleton(buf) if buf_is_ar else franco_skeleton(buf))
            buf = ""
        buf += ch
        buf_is_ar = is_ar
    if buf:
        out.append(arabic_skeleton(buf) if buf_is_ar else franco_skeleton(buf))
    return "".join(out)


# --- similarity measures -------------------------------------------------------
def bigrams(s):
    return [s[i:i + 2] for i in range(len(s) - 1)] if len(s) > 1 else [s]


def dice(a, b):
    """Fast similarity for whole lines: overlap of skeleton bigrams (0..1)."""
    if not a or not b:
        return 0.0
    ba, bb = {}, {}
    for g in bigrams(a):
        ba[g] = ba.get(g, 0) + 1
    for g in bigrams(b):
        bb[g] = bb.get(g, 0) + 1
    common = sum(min(v, bb.get(g, 0)) for g, v in ba.items())
    return 2 * common / (sum(ba.values()) + sum(bb.values()))


def edit_dist(a, b):
    """Levenshtein distance: how many letters must be added, removed or changed
    to turn a into b ('FRS' vs 'FRSN' = 1)."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def edit_sim(a, b):
    """Edit distance turned into a 0..1 similarity: 1 - distance / longer length.
    So 70% means: at most 1 different letter in a 4-letter word, 2 in a 7-letter word."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return 1 - edit_dist(a, b) / max(len(a), len(b))


def line_sim(franco_line, arabic_line):
    return dice(franco_skeleton(franco_line), arabic_skeleton(arabic_line))


# --- line alignment -------------------------------------------------------------
def align_lines(fl, el, skip_penalty=0.0, band=6, min_link=0.5, merge_penalty=0.05):
    """Align two lists of lines, allowing 1-1, 1-2, 2-1 and 1-0 / 0-1 (skip).
    Dynamic programming that maximises total similarity, the same idea as
    Gale-Church sentence alignment but scored with skeleton similarity.
    Also allows 1-3 and 3-1, because Arabic often has a line break where Franco has none.
    Returns a list of (franco_text, arabic_text, similarity) for every non-skip link."""
    n, m = len(fl), len(el)
    fs = [franco_skeleton(x) for x in fl]
    es = [arabic_skeleton(x) for x in el]
    NEG = float("-inf")
    best = [[NEG] * (m + 1) for _ in range(n + 1)]
    back = [[None] * (m + 1) for _ in range(n + 1)]
    best[0][0] = 0.0
    moves = [(1, 1), (1, 2), (2, 1), (1, 3), (3, 1), (1, 0), (0, 1)]
    width = band + abs(n - m)          # only look near the diagonal: much faster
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
                    sim = dice("".join(fs[i:ni]), "".join(es[j:nj]))
                    score = (sim - min_link) * (di + dj) / 2 - merge_penalty * (di + dj - 2)
                if best[i][j] + score > best[ni][nj]:
                    best[ni][nj] = best[i][j] + score
                    back[ni][nj] = (i, j)
    links, i, j = [], n, m
    while (i, j) != (0, 0):
        pi, pj = back[i][j]
        if i > pi and j > pj:
            f = " ".join(fl[pi:i])
            e = " ".join(el[pj:j])
            links.append((f, e, dice("".join(fs[pi:i]), "".join(es[pj:j]))))
        i, j = pi, pj
    return links[::-1]
