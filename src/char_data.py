"""Character-level data for the neural models (BiLSTM now, Transformer later).

* Vocabularies: data/vocab_src.json, data/vocab_tgt.json (<pad>=0 <bos>=1 <eos>=2 <unk>=3).
* Long lines: lines are cut into segments of at most `max_len` source characters.
    - training: a (Franco, Egyptian) pair is cut only where BOTH sides can be cut into the same number of
      pieces: first at sentence ends (. ! ? / . ! ? ؟), then at commas (, ; / ، , ؛ ;). Each source
      piece is paired with the matching target piece, and neighbouring pieces are merged again up to
      max_len. If that fails and both sides have the same number of words, the pair is cut at word
      boundaries (word i <-> word i). Segments that still cannot be cut are dropped from TRAINING only
      and counted in the cache's meta.json. Dev/test are never dropped (see segment_source).
    - inference: the source alone is cut the same way (plus at spaces as a last resort); the outputs are
      joined with a space. See `segment_source`.
* Train cache: the encoded train set is stored once as flat uint16 arrays + int64 offsets in
  data/processed/char_cache/train_L<max_len>/ (memory-mapped, about 2 bytes per character).

Usage:  python src/char_data.py --max_len 512      # build the train cache and print its statistics
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PAD, BOS, EOS, UNK = 0, 1, 2, 3
CACHE_DIR = os.path.join(ROOT, "data", "processed", "char_cache")

# cut points: after the punctuation, at the following whitespace
_LEVELS = [
    (re.compile(r"(?<=[.!?])\s+"), re.compile(r"(?<=[.!?؟])\s+")),
    (re.compile(r"(?<=[,;])\s+"), re.compile(r"(?<=[،,؛;])\s+")),
]
_SPACE = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------
class Vocab:
    def __init__(self, path: str):
        with open(path, encoding="utf-8") as fh:
            self.stoi: dict[str, int] = json.load(fh)
        self.itos = [""] * len(self.stoi)
        for ch, i in self.stoi.items():
            self.itos[i] = ch
        # code point -> id lookup table (fast vectorised encoding)
        self.table = np.full(0x110000, UNK, dtype=np.uint16)
        for ch, i in self.stoi.items():
            if len(ch) == 1:
                self.table[ord(ch)] = i

    def __len__(self):
        return len(self.itos)

    def encode_many(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """-> (flat uint16 ids, lengths int64). No <bos>/<eos>."""
        lens = np.fromiter((len(t) for t in texts), dtype=np.int64, count=len(texts))
        cps = np.frombuffer("".join(texts).encode("utf-32-le"), dtype=np.uint32)
        return self.table[cps], lens

    def encode(self, text: str) -> np.ndarray:
        return self.encode_many([text])[0]

    def decode(self, ids) -> str:
        out = []
        for i in ids:
            i = int(i)
            if i == EOS:
                break
            if i > UNK:
                out.append(self.itos[i])
        return "".join(out)


def load_vocabs():
    return (Vocab(os.path.join(ROOT, "data", "vocab_src.json")),
            Vocab(os.path.join(ROOT, "data", "vocab_tgt.json")))


# ---------------------------------------------------------------------------
# Segmentation of long lines
# ---------------------------------------------------------------------------
def _merge(pieces, max_len, key=len):
    """Greedily merge consecutive pieces (strings or pairs) while the source stays <= max_len."""
    out, cur = [], None
    for p in pieces:
        if cur is None:
            cur = p
            continue
        joined = (cur + " " + p) if isinstance(p, str) else (cur[0] + " " + p[0], cur[1] + " " + p[1])
        if key(joined) <= max_len:
            cur = joined
        else:
            out.append(cur)
            cur = p
    if cur is not None:
        out.append(cur)
    return out


def segment_pair(f: str, e: str, max_len: int, level: int = 0):
    """Cut a training pair into aligned segments with source length <= max_len.
    Returns (segments, n_dropped_source_chars)."""
    if len(f) <= max_len:
        return [(f, e)], 0
    if level >= len(_LEVELS):
        return _word_cut(f, e, max_len) or _clause_align(f, e, max_len)
    rf, re_ = _LEVELS[level]
    fs, es = rf.split(f), re_.split(e)
    if len(fs) < 2 or len(fs) != len(es):           # no cut, or the two sides disagree: try finer cuts
        return segment_pair(f, e, max_len, level + 1)
    out, dropped = [], 0
    for a, b in _merge(list(zip(fs, es)), max_len, key=lambda p: len(p[0])):
        segs, d = segment_pair(a, b, max_len, level + 1)
        out += segs
        dropped += d
    return out, dropped


def _word_cut(f, e, max_len):
    """Both sides have the same number of words: word i <-> word i, so cut at any space.
    Returns (segments, dropped) or None if the word counts differ."""
    fw, ew = f.split(), e.split()
    if len(fw) < 2 or len(fw) != len(ew):
        return None
    out, dropped = [], 0
    for a, b in _merge(list(zip(fw, ew)), max_len, key=lambda p: len(p[0])):
        if len(a) <= max_len:
            out.append((a, b))
        else:                                        # a single "word" longer than max_len
            dropped += len(a)
    return out, dropped


# same thresholds as the line alignment in src/build_clean.py
ALIGN_MIN_SIM, RATIO_MIN, RATIO_MAX = 0.6, 0.5, 1.3
_CLAUSE_F = re.compile(r"(?<=[.!?,;])\s+")
_CLAUSE_E = re.compile(r"(?<=[.!?؟،,؛;])\s+")


def _clause_align(f, e, max_len):
    """Punctuation counts differ: pair clauses by consonant-skeleton similarity (the aligner used for lines in
    build_clean.py, links 1-1/1-2/2-1/1-3/3-1), keep confident links only. Unmatched clauses are dropped."""
    from align_fast import align_lines
    fs, es = _CLAUSE_F.split(f), _CLAUSE_E.split(e)
    if len(fs) < 2 or len(es) < 2:
        return [], len(f)
    out, kept = [], 0
    for a, b, sim in align_lines(fs, es):
        if sim < ALIGN_MIN_SIM or not RATIO_MIN <= len(b) / max(1, len(a)) <= RATIO_MAX:
            continue
        if len(a) <= max_len:
            out.append((a, b)); kept += len(a)
        else:
            wc = _word_cut(a, b, max_len)
            if wc:
                out += wc[0]; kept += len(a) - wc[1]
    return out, max(0, len(f) - kept - (len(out) - 1))


def segment_source(f: str, max_len: int) -> list[str]:
    """Cut a source line (inference) into pieces of at most max_len characters."""
    if len(f) <= max_len:
        return [f]
    for rf, _ in _LEVELS:
        parts = rf.split(f)
        if len(parts) > 1:
            out = []
            for p in _merge(parts, max_len):
                out += segment_source(p, max_len)
            return out
    words = _SPACE.split(f)
    if len(words) > 1:
        return _merge(words, max_len)
    return [f[i:i + max_len] for i in range(0, len(f), max_len)]


# ---------------------------------------------------------------------------
# Train cache
# ---------------------------------------------------------------------------
def cache_path(max_len: int, split: str = "train") -> str:
    return os.path.join(CACHE_DIR, f"{split}_L{max_len}")


def build_cache(max_len: int, split: str = "train", limit: int | None = None) -> str:
    import pandas as pd
    vs, vt = load_vocabs()
    src_csv = os.path.join(ROOT, "data", f"{split}_norm.csv")
    out_dir = cache_path(max_len, split) + (f"_n{limit}" if limit else "")
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    S, SL, T, TL = [], [], [], []
    st = {"lines": 0, "lines_kept_whole": 0, "lines_segmented": 0, "lines_dropped": 0, "segments": 0,
          "src_chars_total": 0, "src_chars_dropped": 0}
    for df in pd.read_csv(src_csv, dtype=str, keep_default_na=False, chunksize=200_000,
                          usecols=["Franco_norm", "Egyptian"]):
        fs, es = [], []
        for f, e in zip(df.Franco_norm, df.Egyptian):
            if limit and st["lines"] >= limit:
                break
            st["lines"] += 1
            st["src_chars_total"] += len(f)
            if not f or not e:
                st["lines_dropped"] += 1
                continue
            segs, dropped = segment_pair(f, e, max_len)
            st["src_chars_dropped"] += dropped
            if not segs:
                st["lines_dropped"] += 1
            elif len(segs) == 1 and dropped == 0 and segs[0][0] == f:
                st["lines_kept_whole"] += 1
            else:
                st["lines_segmented"] += 1
            for a, b in segs:
                fs.append(a)
                es.append(b)
        st["segments"] += len(fs)
        if fs:
            s, sl = vs.encode_many(fs)
            t, tl = vt.encode_many(es)
            S.append(s); SL.append(sl); T.append(t); TL.append(tl)
        print(f"  {st['lines']:,} lines, {st['segments']:,} segments ({time.time() - t0:.0f}s)", flush=True)
        if limit and st["lines"] >= limit:
            break
    for name, parts, lens in [("src", S, SL), ("tgt", T, TL)]:
        flat = np.concatenate(parts)
        ln = np.concatenate(lens)
        off = np.zeros(len(ln) + 1, dtype=np.int64)
        np.cumsum(ln, out=off[1:])
        np.save(os.path.join(out_dir, f"{name}.npy"), flat)
        np.save(os.path.join(out_dir, f"{name}_off.npy"), off)
    st["max_len"] = max_len
    st["src_chars_dropped_pct"] = round(100 * st["src_chars_dropped"] / max(1, st["src_chars_total"]), 3)
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(st, fh, indent=2)
    print(json.dumps(st, indent=2))
    return out_dir


class PairCache:
    """Memory-mapped encoded pairs. src(i)/tgt(i) -> uint16 arrays."""

    def __init__(self, path: str):
        self.src = np.load(os.path.join(path, "src.npy"), mmap_mode="r")
        self.tgt = np.load(os.path.join(path, "tgt.npy"), mmap_mode="r")
        self.so = np.load(os.path.join(path, "src_off.npy"))
        self.to = np.load(os.path.join(path, "tgt_off.npy"))
        self.src_len = np.diff(self.so)
        self.tgt_len = np.diff(self.to)
        with open(os.path.join(path, "meta.json"), encoding="utf-8") as fh:
            self.meta = json.load(fh)

    def __len__(self):
        return len(self.src_len)

    def pair(self, i):
        return self.src[self.so[i]:self.so[i + 1]], self.tgt[self.to[i]:self.to[i + 1]]


def token_batches(lengths: np.ndarray, max_tokens: int, rng: np.random.Generator, pool: int = 200):
    """Length-bucketed batches: shuffle, sort within pools of ~`pool` batches, cut by padded token count,
    then shuffle the batches. Returns a list of index arrays."""
    idx = rng.permutation(len(lengths))
    approx = max(1, max_tokens // max(1, int(np.median(lengths)) + 2))
    step = approx * pool
    batches = []
    for s in range(0, len(idx), step):
        chunk = idx[s:s + step]
        chunk = chunk[np.argsort(lengths[chunk], kind="stable")]
        start, longest = 0, 0
        for j, i in enumerate(chunk):
            L = int(lengths[i]) + 2
            longest = max(longest, L)
            if longest * (j - start + 1) > max_tokens and j > start:
                batches.append(chunk[start:j])
                start, longest = j, L
        batches.append(chunk[start:])
    order = rng.permutation(len(batches))
    return [batches[k] for k in order]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--split", default="train")
    ap.add_argument("--limit", type=int, default=None, help="only the first N lines (smoke tests)")
    args = ap.parse_args()
    build_cache(args.max_len, args.split, args.limit)


if __name__ == "__main__":
    main()
