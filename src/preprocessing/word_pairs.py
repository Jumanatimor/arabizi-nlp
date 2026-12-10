"""Word-pair removal for TA notes 2 and 3 (Arabic words in Franco / English words in the target).

Moved verbatim from the teammate's former src/preprocessing/split.py (the 60/20/20 split script, now deleted;
the team split is src/split.py + data/splits/*_ids.txt). Used by src/build_clean.py. Code is unchanged, so
cleaning output is byte-identical.
"""
import re

from align import arabic_skeleton, edit_dist, edit_sim, mixed_skeleton

ARABIC_LETTER = re.compile("[ء-يـٱ-ۓ]")  # letters + tatweel
LATIN_LETTER = re.compile("[A-Za-z]")

TO_WESTERN = str.maketrans("\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669", "0123456789")
EDGE_PUNCT = re.compile(r"^[^\w]+|[^\w]+$")


def core(token):
    """Token without surrounding punctuation, lowercased, digits made Western,
    so 'XML,' in Franco matches 'XML،' or '(xml)' in the target."""
    return EDGE_PUNCT.sub("", token.translate(TO_WESTERN)).lower()


def remove_foreign_word_pairs(f, e, fuzzy=True, min_sim=0.7, max_dist=None):
    """TA notes 2 and 3, word level.
    - Latin word in the target -> find its partner in Franco, remove both.
    - Arabic word in Franco    -> find its partner in the target, remove both.
    First we try an EXACT match. If that fails and fuzzy=True, we look for the
    most SIMILAR word near the same position in the other line:
      * English in target: closest Franco word by spelling ('DNSCrypt' ~ 'dnscrypt,'),
        or a Franco word that contains it ('بـOpenDNS' ~ 'b-OpenDNS').
      * Arabic in Franco: compare consonant skeletons, so 'feيروس' (F R S)
        matches 'فيروس' (F R S) and 'khلال' matches 'خلال'.
    If a foreign word still has no confident partner, return None (line dropped).
    Returns (franco, egyptian, n_exact, n_fuzzy) or None."""
    ft, et = f.split(), e.split()
    if not any(LATIN_LETTER.search(t) for t in et) and not any(ARABIC_LETTER.search(t) for t in ft):
        return f, e, 0, 0
    f_keep, e_keep = [True] * len(ft), [True] * len(et)
    f_core, e_core = [core(t) for t in ft], [core(t) for t in et]
    n_exact = n_fuzzy = 0

    def exact(c, dst_core, dst_keep):
        for j, d in enumerate(dst_core):
            if dst_keep[j] and d and d == c:
                return j
        return None

    def window(i, n_src, n_dst):
        """Positions in the other line close to where word i should be."""
        centre = i * n_dst / max(1, n_src)
        w = max(3, int(0.15 * n_dst))
        return range(max(0, int(centre - w)), min(n_dst, int(centre + w) + 1))

    def close_enough(a, b):
        """max_dist set: at most that many different letters (absolute distance).
        Otherwise: similarity ratio >= min_sim. Returns a score, higher = better, or None."""
        if max_dist is not None:
            d = edit_dist(a, b)
            return -d if d <= max_dist and d < max(len(a), len(b)) else None
        s = edit_sim(a, b)
        return s if s >= min_sim else None

    def fuzzy_latin(i):
        latin = "".join(LATIN_LETTER.findall(et[i])).lower()
        best, best_j = None, None
        for j in window(i, len(et), len(ft)):
            if not f_keep[j]:
                continue
            fl = "".join(LATIN_LETTER.findall(ft[j])).lower()
            if not fl:
                continue
            s = 1.0 if (len(latin) >= 3 and latin in fl) else close_enough(latin, fl)
            if s is not None and (best is None or s > best):
                best, best_j = s, j
        return best_j

    def fuzzy_arabic(i):
        sk = mixed_skeleton(ft[i])
        if len(sk) < 2:
            return None
        best, best_j = None, None
        for j in window(i, len(ft), len(et)):
            if not e_keep[j]:
                continue
            s = close_enough(sk, arabic_skeleton(et[j]))
            if s is not None and (best is None or s > best):
                best, best_j = s, j
        return best_j

    for i, t in enumerate(et):                       # English in the target
        if LATIN_LETTER.search(t):
            j = None if ARABIC_LETTER.search(t) else exact(e_core[i], f_core, f_keep)
            if j is not None:
                n_exact += 1
            elif fuzzy and (j := fuzzy_latin(i)) is not None:
                n_fuzzy += 1
            else:
                return None
            e_keep[i] = f_keep[j] = False
    for i, t in enumerate(ft):                       # Arabic in Franco
        if f_keep[i] and ARABIC_LETTER.search(t):
            j = None if LATIN_LETTER.search(t) else exact(f_core[i], e_core, e_keep)
            if j is not None:
                n_exact += 1
            elif fuzzy and (j := fuzzy_arabic(i)) is not None:
                n_fuzzy += 1
            else:
                return None
            f_keep[i] = e_keep[j] = False
    f2 = " ".join(t for t, k in zip(ft, f_keep) if k)
    e2 = " ".join(t for t, k in zip(et, e_keep) if k)
    if not LATIN_LETTER.search(f2) or not ARABIC_LETTER.search(e2):
        return None                                  # nothing real left, e.g. just "-"
    if LATIN_LETTER.search(e2) or ARABIC_LETTER.search(f2):
        return None
    return f2, e2, n_exact, n_fuzzy
