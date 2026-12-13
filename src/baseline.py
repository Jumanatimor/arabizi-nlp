"""Dictionary + rule-based baselines (B0-B3) and the `predict()` entry point.

    B0  rules only: hand-written greedy longest-match character map (defaults chosen from the EDA
        association statistics, results/eda/arabizi_conventions.csv)
    B1  word dictionary: Franco word -> most frequent Egyptian word, learned from train line pairs
        with equal token counts; unseen words fall back to B0
    B2  B1 + context: for ambiguous Franco words, a (previous Franco word, word) bigram lookup first
    B3  B2 with a learned character model as the fallback instead of B0: each Franco word is cut into
        units (sh, kh, 3', aa, ...); units are aligned to Arabic substrings by dynamic programming
        (2 rounds of hard EM seeded by the B0 map) and the most frequent output for
        (previous unit, unit, next unit) is used, backing off to (unit, position) and (unit).

Everything is learned from data/train.csv only. Source text goes through normalize.normalize_franco
with the given config; the target is never normalized.

Usage:
    python src/baseline.py --systems B0 B1 B2 B3          # train on data/train.csv, score dev, log
    from baseline import predict; predict("ana 3ayez aro7 el beet")   # best saved baseline
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import re
import sys
import time
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from normalize import DEFAULT_CONFIG, load_config, normalize_franco, western_to_arabic_digits  # noqa: E402

# ---------------------------------------------------------------------------
# Tokenization shared by all systems
# ---------------------------------------------------------------------------
_EDGE = re.compile(r"^([^\w']*)(.*?)([^\w']*)$", re.S)
PUNCT_MAP = {",": "،", "?": "؟", ";": "؛"}           # Franco , ? ; are written ، ؟ ؛ in the target
_NUMBER = re.compile(r"^\d+(?:[.,:/]\d+)*%?$")
_ARABIC = re.compile("[؀-ۿ]")
_HAS_LETTER = re.compile(r"[a-z]", re.I)


def split_token(tok: str):
    """'(3ala,' -> ('(', '3ala', ',')"""
    m = _EDGE.match(tok)
    return m.group(1), m.group(2), m.group(3)


def map_punct(p: str) -> str:
    return "".join(PUNCT_MAP.get(c, c) for c in p)


def target_core(tok: str) -> str:
    return re.sub(r"^[^\w]+|[^\w]+$", "", tok)


# ---------------------------------------------------------------------------
# B0: hand-written rules
# ---------------------------------------------------------------------------
# Longest match first. Values chosen from EDA association stats (see module docstring).
RULES_MEDIAL = {
    "7'": "خ", "3'": "غ", "6'": "ظ", "9'": "ض", "'6": "ظ",
    "sh": "ش", "ch": "ش", "kh": "خ", "gh": "غ", "th": "ث", "dh": "ذ",
    "aa": "ا", "ee": "ي", "ii": "ي", "ei": "ي", "ai": "ي", "ay": "ي", "ey": "ي",
    "oo": "و", "ou": "و", "uu": "و", "aw": "و", "ow": "و",
    "2": "ق", "3": "ع", "5": "خ", "6": "ط", "7": "ح", "8": "ق", "9": "ق",
    "b": "ب", "p": "ب", "t": "ت", "g": "ج", "j": "ج", "h": "ه", "d": "د", "r": "ر", "z": "ز",
    "s": "س", "c": "ك", "f": "ف", "v": "ف", "q": "ق", "k": "ك", "l": "ل", "m": "م", "n": "ن",
    "w": "و", "y": "ي", "x": "كس",
    "a": "", "e": "", "i": "", "o": "", "u": "",     # medial short vowels are not written
    "'": "ء",
}
RULES_INITIAL = {"el": "ال", "al": "ال", "il": "ال", "a": "أ", "e": "إ", "i": "إ", "o": "أ", "u": "أ",
                 "aa": "آ", "ee": "إي", "ii": "إي", "oo": "أو", "ou": "أو"}
RULES_FINAL = {"ah": "ه", "eh": "ه", "a": "ة", "e": "ي", "i": "ي", "y": "ي", "o": "و", "u": "و", "ee": "ي", "aa": "ا"}
_MAXLEN = 3


def rules_word(w: str) -> str:
    """B0 transliteration of one lowercase Franco word (no edge punctuation)."""
    w = w.lower()
    out, i, n = [], 0, len(w)
    while i < n:
        if w[i] == "-":                       # el-kelb, b-el: hyphens join clitics
            i += 1
            continue
        done = False
        for L in range(min(_MAXLEN, n - i), 0, -1):
            seg = w[i:i + L]
            if i == 0 and seg in RULES_INITIAL and (L < n):
                out.append(RULES_INITIAL[seg]); i += L; done = True; break
            if i + L == n and i > 0 and seg in RULES_FINAL:
                out.append(RULES_FINAL[seg]); i += L; done = True; break
            if seg in RULES_MEDIAL:
                out.append(RULES_MEDIAL[seg]); i += L; done = True; break
        if not done:                           # digits 0/1/4, accented letters, etc.: copy
            ch = w[i]
            out.append(western_to_arabic_digits(ch) if ch.isdigit() else ch)
            i += 1
    return "".join(out)


# ---------------------------------------------------------------------------
# B3: learned unit -> Arabic substring model
# ---------------------------------------------------------------------------
UNITS = sorted(set(RULES_MEDIAL) | set(RULES_INITIAL) | set(RULES_FINAL) | {"-"}, key=len, reverse=True)


def units_of(w: str):
    out, i = [], 0
    while i < len(w):
        for L in range(min(_MAXLEN, len(w) - i), 0, -1):
            if w[i:i + L] in UNITS or L == 1:
                out.append(w[i:i + L]); i += L; break
    return out


class CharModel:
    """Context-dependent unit->substring map learned from aligned word pairs."""
    MAX_OUT = 3

    def __init__(self):
        self.ctx = {}     # (prev, unit, next) -> best output
        self.pos = {}     # (unit, position) -> best output
        self.uni = {}     # unit -> best output

    @staticmethod
    def _seed_logp(u, seg, pos):
        """Initial score from the B0 map: exact rule output is likely, others possible."""
        rule = (RULES_INITIAL if pos == "B" else RULES_FINAL if pos == "E" else {}).get(u, RULES_MEDIAL.get(u, u))
        if seg == rule:
            return 0.0
        if seg == "":
            return -3.0
        return -4.0 - len(seg)

    def _align(self, us, ar, score):
        """Best segmentation of `ar` into len(us) pieces (each 0..MAX_OUT chars)."""
        n, m = len(us), len(ar)
        NEG = -1e18
        best = [[NEG] * (m + 1) for _ in range(n + 1)]
        back = [[0] * (m + 1) for _ in range(n + 1)]
        best[0][0] = 0.0
        for i in range(n):
            pos = "B" if i == 0 else ("E" if i == n - 1 else "M")
            for j in range(m + 1):
                if best[i][j] == NEG:
                    continue
                for L in range(0, min(self.MAX_OUT, m - j) + 1):
                    s = best[i][j] + score(us[i], ar[j:j + L], pos)
                    if s > best[i + 1][j + L]:
                        best[i + 1][j + L] = s
                        back[i + 1][j + L] = L
        if best[n][m] == NEG:
            return None
        segs, j = [], m
        for i in range(n, 0, -1):
            L = back[i][j]
            segs.append(ar[j - L:j]); j -= L
        return segs[::-1]

    def fit(self, word_pairs: Counter, rounds: int = 2, max_types: int = 400_000):
        pairs = [(f, e, c) for (f, e), c in word_pairs.most_common(max_types)
                 if _HAS_LETTER.search(f) and not _ARABIC.search(f) and re.fullmatch("[ء-ي]+", e)]
        score = self._seed_logp
        for _ in range(rounds):
            joint, tot = Counter(), Counter()
            aligned = []
            for f, e, c in pairs:
                us = units_of(f)
                segs = self._align(us, e, score)
                if segs is None:
                    continue
                aligned.append((us, segs, c))
                for i, (u, s) in enumerate(zip(us, segs)):
                    pos = "B" if i == 0 else ("E" if i == len(us) - 1 else "M")
                    joint[(u, pos, s)] += c
                    tot[(u, pos)] += c
            probs = {k: math.log(v / tot[k[:2]]) for k, v in joint.items()}
            score = lambda u, s, pos, P=probs: P.get((u, pos, s), -12.0)  # noqa: E731
        ctx, pos_c, uni = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
        for us, segs, c in aligned:
            for i, (u, s) in enumerate(zip(us, segs)):
                prev = us[i - 1] if i else "<w>"
                nxt = us[i + 1] if i + 1 < len(us) else "</w>"
                ctx[(prev, u, nxt)][s] += c
                pos_c[(u, "B" if i == 0 else ("E" if i == len(us) - 1 else "M"))][s] += c
                uni[u][s] += c
        self.ctx = {k: v.most_common(1)[0][0] for k, v in ctx.items() if sum(v.values()) >= 3}
        self.pos = {k: v.most_common(1)[0][0] for k, v in pos_c.items()}
        self.uni = {k: v.most_common(1)[0][0] for k, v in uni.items()}
        return self

    def word(self, w: str) -> str:
        w = w.lower()
        us = units_of(w)
        out = []
        for i, u in enumerate(us):
            prev = us[i - 1] if i else "<w>"
            nxt = us[i + 1] if i + 1 < len(us) else "</w>"
            p = "B" if i == 0 else ("E" if i == len(us) - 1 else "M")
            s = self.ctx.get((prev, u, nxt))
            if s is None:
                s = self.pos.get((u, p))
            if s is None:
                s = self.uni.get(u)
            if s is None:
                s = western_to_arabic_digits(u) if u.isdigit() else rules_word(u)
            out.append(s)
        return "".join(out)


# ---------------------------------------------------------------------------
# The transliterator (B0..B3 differ only in which parts are switched on)
# ---------------------------------------------------------------------------
class Transliterator:
    def __init__(self, norm_cfg: dict | None = None, use_dict=True, use_context=True, fallback="rules",
                 min_ctx_count=3, pair_filter=True, min_skeleton_sim=0.5, min_ctx_share=0.5):
        self.cfg = dict(DEFAULT_CONFIG if norm_cfg is None else norm_cfg)
        self.use_dict, self.use_context, self.fallback = use_dict, use_context, fallback
        self.min_ctx_count = min_ctx_count
        self.pair_filter, self.min_skeleton_sim = pair_filter, min_skeleton_sim
        self.min_ctx_share = min_ctx_share
        self.dict, self.ctx, self.char = {}, {}, None
        self.stats = {}

    # ---- training -----------------------------------------------------------
    def _token_pairs(self, pairs):
        """Yield (franco_tokens, egyptian_tokens) for lines with equal token counts."""
        for item in pairs:
            f, e = item[-2], item[-1]               # accepts (f, e) or (id, f, e)
            ft = [split_token(t)[1].lower() for t in normalize_franco(f, self.cfg).split()]
            et = [target_core(t) for t in e.split()]
            self._n_lines += 1
            if len(ft) == len(et):
                self._n_eq += 1
                yield ft, et

    def fit(self, pairs):
        """pairs: a re-iterable sequence (list) of (franco_line, egyptian_line) or (id, franco, egyptian).
        Franco is normalized here. Two passes (dictionary, then context) so no token lists are stored."""
        if not self.use_dict and self.fallback != "ngram":
            return self
        if not isinstance(pairs, (list, tuple)):
            pairs = list(pairs)
        uni = Counter()
        self._n_lines = self._n_eq = 0
        for ft, et in self._token_pairs(pairs):
            for a, b in zip(ft, et):
                if a and b:
                    uni[(a, b)] += 1
        n_lines, n_eq = self._n_lines, self._n_eq
        if self.pair_filter:
            valid = self._plausible_pairs(uni)
            rej_types = len(uni) - len(valid)
            rej_tok = sum(c for k, c in uni.items() if k not in valid)
            uni = Counter({k: c for k, c in uni.items() if k in valid})
        by_f = defaultdict(Counter)
        for (a, b), c in uni.items():
            by_f[a][b] += c
        self.dict = {a: c.most_common(1)[0][0] for a, c in by_f.items()}
        self.stats = {"train_lines": n_lines, "train_lines_equal_tokens": n_eq,
                      "dict_entries": len(self.dict), "word_pairs": sum(uni.values())}
        if self.pair_filter:
            self.stats["pair_types_rejected_by_filter"] = rej_types
            self.stats["pair_tokens_rejected_by_filter"] = rej_tok
        if self.use_context:
            ambiguous = {a for a, c in by_f.items() if len(c) > 1 and c.most_common(1)[0][1] / sum(c.values()) < 0.95}
            big = defaultdict(Counter)
            for ft, et in self._token_pairs(pairs):      # second pass
                prev = "<s>"
                for a, b in zip(ft, et):
                    if a in ambiguous and b and (a, b) in uni:
                        big[(prev, a)][b] += 1
                    prev = a
            self.ctx = {}
            for k, c in big.items():
                best, n = c.most_common(1)[0]
                if n >= self.min_ctx_count and n / sum(c.values()) >= self.min_ctx_share and best != self.dict.get(k[1]):
                    self.ctx[k] = best
            self.stats["context_entries"] = len(self.ctx)
            self.stats["ambiguous_words"] = len(ambiguous)
        if self.fallback == "ngram":
            self.char = CharModel().fit(uni)
        if not self.use_dict:
            self.dict, self.ctx = {}, {}
        return self

    def _plausible_pairs(self, uni):
        """Keep (franco, arabic) word pairs whose consonant skeletons are similar
        (preprocessing/align.py skeletons). Rejects position-shifted pairs such as
        ('el', 'في') that appear when 'el' is written apart but token counts still match."""
        sys.path.insert(0, os.path.join(HERE, "preprocessing"))
        from align import arabic_skeleton, franco_skeleton
        from rapidfuzz.distance import Levenshtein as Lev
        fsk, ask, keep = {}, {}, set()
        for (a, b) in uni:
            if a not in fsk:
                fsk[a] = franco_skeleton(a)
            if b not in ask:
                ask[b] = arabic_skeleton(b)
            sa, sb = fsk[a], ask[b]
            if (not sa and not sb) or _NUMBER.match(a) or not _HAS_LETTER.search(a):
                keep.add((a, b))                 # vowel-only words (ana, aw), numbers, symbols
            elif sa and sb and Lev.normalized_similarity(sa, sb) >= self.min_skeleton_sim:
                keep.add((a, b))
        return keep

    # ---- inference -----------------------------------------------------------
    def word(self, core: str, prev: str):
        """Returns (arabic, seen_in_dict)."""
        if not core:
            return "", True
        if _NUMBER.match(core):
            return western_to_arabic_digits(core), True
        if _ARABIC.search(core) and not _HAS_LETTER.search(core):
            return western_to_arabic_digits(core), True
        if self.use_context and (prev, core) in self.ctx:
            return self.ctx[(prev, core)], True
        if core in self.dict:
            return self.dict[core], True
        if self.fallback == "ngram" and self.char is not None:
            return self.char.word(core), False
        return rules_word(core), False

    def predict_line(self, line: str, normalized: bool = False, return_seen: bool = False):
        if not normalized:
            line = normalize_franco(line, self.cfg)
        out, seen, prev = [], [], "<s>"
        for tok in line.split():
            pre, core, suf = split_token(tok)
            core_l = core.lower()
            ar, s = self.word(core_l, prev)
            out.append(map_punct(pre) + ar + map_punct(suf))
            seen.append(s)
            prev = core_l
        res = " ".join(out)
        return (res, seen) if return_seen else res

    def predict(self, franco_text: str) -> str:
        """Whole text (may contain several lines) -> Arabic, line structure kept."""
        norm = normalize_franco(franco_text, self.cfg)
        return "\n".join(self.predict_line(l, normalized=True) for l in norm.split("\n"))

    def variant(self, use_dict=None, use_context=None, fallback=None):
        """Same learned tables, different switches (B0..B3 share one training pass)."""
        import copy
        v = copy.copy(self)
        if use_dict is not None:
            v.use_dict = use_dict
        if use_context is not None:
            v.use_context = use_context
        if fallback is not None:
            v.fallback = fallback
        if not v.use_dict:
            v.dict, v.ctx = {}, {}
        return v

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(self, fh, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load(path):
        class _Unpickler(pickle.Unpickler):
            # models saved by `python src/baseline.py` record their classes as __main__.X;
            # resolve them from this module so they load from anywhere
            def find_class(self, module, name):
                if module == "__main__" and name in ("Transliterator", "CharModel"):
                    return globals()[name]
                return super().find_class(module, name)
        with open(path, "rb") as fh:
            return _Unpickler(fh).load()


# ---------------------------------------------------------------------------
# Public entry point for the demo and later stages
# ---------------------------------------------------------------------------
BEST_MODEL = os.path.join(ROOT, "models", "baseline_best.pkl")
_loaded = None


def predict(franco_text: str) -> str:
    """Transliterate Franco text with the best saved baseline (models/baseline_best.pkl)."""
    global _loaded
    if _loaded is None:
        _loaded = Transliterator.load(BEST_MODEL)
    return _loaded.predict(franco_text)


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------
def load_lines(path, franco_col="Franco", tgt_col="Egyptian", limit_articles=None, every=1):
    import pandas as pd
    cols = ["ID", franco_col, tgt_col]
    out = []
    for df in pd.read_csv(path, dtype=str, keep_default_na=False, usecols=cols, chunksize=500_000):
        for rid, f, e in zip(df["ID"], df[franco_col], df[tgt_col]):
            if every > 1 and int(rid) % every:
                continue
            out.append((rid, f, e))
    return out


def evaluate_system(model: Transliterator, dev, dev_articles=None):
    """dev: list of (ID, franco_line, egyptian_line). Returns scores + predictions."""
    from metrics import char_errors, evaluate, levenshtein
    preds, refs = [], []
    seen_err = Counter()
    n_tok = n_oov = 0
    for rid, f, e in dev:
        p, seen = model.predict_line(f, return_seen=True)
        preds.append(p); refs.append(e)
        for s, tok in zip(seen, normalize_franco(f, model.cfg).split()):
            core = split_token(tok)[1]
            if core and _HAS_LETTER.search(core):
                n_tok += 1
                n_oov += not s
        pt, rt = p.split(), e.split()
        if len(pt) == len(rt) == len(seen):            # word-level CER by seen/unseen
            for a, b, s in zip(pt, rt, seen):
                k = "seen" if s else "unseen"
                seen_err[k + "_d"] += levenshtein(a, b)
                seen_err[k + "_n"] += len(b)
    res = evaluate(preds, refs)
    res["oov_rate"] = n_oov / max(1, n_tok)
    for k in ["seen", "unseen"]:
        res[f"cer_{k}_words"] = seen_err[k + "_d"] / max(1, seen_err[k + "_n"])
    if dev_articles is not None:
        art_pred = [model.predict(f) for _, f, _ in dev_articles]
        art_ref = [e for _, _, e in dev_articles]
        ce = char_errors(art_pred, art_ref)
        res["article_cer"] = sum(d for d, _ in ce) / max(1, sum(n for _, n in ce))
    return res, preds, refs


def main():
    from leaderboard import log_result
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="+", default=["B0", "B1", "B2", "B3"])
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "normalize.json"))
    ap.add_argument("--train", default=os.path.join(ROOT, "data", "train.csv"))
    ap.add_argument("--dev", default=os.path.join(ROOT, "data", "dev.csv"))
    ap.add_argument("--dev_articles", default=os.path.join(ROOT, "data", "dev_articles.csv"))
    ap.add_argument("--raw", action="store_true", help="train and score on the *_raw columns (no TA cleaning)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--save_best", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config if os.path.exists(args.config) else None)
    fc, tc = ("Franco_raw", "Egyptian_raw") if args.raw else ("Franco", "Egyptian")
    t0 = time.time()
    train = load_lines(args.train, fc, tc)
    dev = load_lines(args.dev, fc, tc)
    arts = load_lines(args.dev_articles, fc, tc)
    print(f"loaded train {len(train):,} / dev {len(dev):,} lines, {len(arts):,} dev articles ({time.time()-t0:.0f}s)")
    specs = {"B0": dict(use_dict=False, use_context=False, fallback="rules"),
             "B1": dict(use_dict=True, use_context=False, fallback="rules"),
             "B2": dict(use_dict=True, use_context=True, fallback="rules"),
             "B3": dict(use_dict=True, use_context=True, fallback="ngram")}
    t1 = time.time()
    full = Transliterator(cfg, use_dict=True, use_context=True,
                          fallback="ngram" if "B3" in args.systems else "rules").fit(train)
    del train
    print(f"trained once in {time.time()-t1:.0f}s: {full.stats}")
    best = None
    for name in args.systems:
        t1 = time.time()
        m = full.variant(**specs[name])
        res, preds, refs = evaluate_system(m, dev, arts)
        sysname = name + (args.tag or "") + ("_raw" if args.raw else "")
        print(f"{sysname}: {json.dumps({k: round(v, 5) if isinstance(v, float) else v for k, v in res.items()})} "
              f"stats={m.stats} ({time.time()-t1:.0f}s)")
        notes = (f"line-level dev; article_cer={res['article_cer']:.5f}; oov={res['oov_rate']:.4f}; "
                 f"cer_seen={res['cer_seen_words']:.4f}; cer_unseen={res['cer_unseen_words']:.4f}")
        log_result(sysname, f"{json.dumps(specs[name])}; norm={json.dumps(cfg)}; cols={fc}/{tc}", res,
                   [i for i, _, _ in dev], preds, refs, notes=notes)
        if best is None or res["cer"] < best[0]:
            best = (res["cer"], m, sysname)
    if args.save_best and best:
        best[1].save(BEST_MODEL)
        print(f"saved {best[2]} -> {BEST_MODEL}")


if __name__ == "__main__":
    main()
