"""Joint decoding: several character models write the answer together.

At every output character each model gives a probability to each next character; the (weighted) average decides.
So one model can correct another in the middle of a word. All models must use the team vocabularies
(data/vocab_*.json), but they can be BiLSTMs and Transformers of any size.

EnsembleModel has the same greedy() / beam() interface as the single models, so transliterate_lines() and
predict.py (--mode average) use it unchanged.

Usage (compare every single model and every combination on a fixed dev sample, then score the best on full dev)
    python src/ensemble.py --runs full_27M wide_v2 full_47M --lines 5000 --beam 3
    python src/ensemble.py --runs full_27M wide_v2 --only_all --full          # just this combination, full dev
Output  results/ensemble.csv (one row per system), and the leaderboard + dev predictions for --full
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from char_data import BOS, EOS, PAD  # noqa: E402

NEG = -1e9


class _LSTMStepper:
    """One decoding step at a time for Seq2SeqBiLSTM."""

    def __init__(self, model, src, src_len, k):
        self.m = model
        enc, keys, mask, (h, c) = model.encode(src, src_len)
        self.enc, self.keys, self.mask = (t.repeat_interleave(k, 0) for t in (enc, keys, mask))
        self.state = (h.repeat_interleave(k, 1).contiguous(), c.repeat_interleave(k, 1).contiguous())

    def step(self, y, t):
        out, self.state = self.m.decoder(self.m.tgt_emb(y), self.state)
        return self.m.attend(out, self.enc, self.keys, self.mask).squeeze(1)

    def reorder(self, idx):
        self.state = tuple(s[:, idx].contiguous() for s in self.state)


class _TransformerStepper:
    """One decoding step at a time for Seq2SeqTransformer (with its key/value cache)."""

    def __init__(self, model, src, src_len, k):
        self.m = model
        kvs, mask = model.encode(src, src_len)
        self.kvs = [(a.repeat_interleave(k, 0), b.repeat_interleave(k, 0)) for a, b in kvs]
        self.mask = mask.repeat_interleave(k, 0)
        self.caches = [{} for _ in model.dec]

    def step(self, y, t):
        return self.m.decode(y, self.kvs, self.mask, self.caches, offset=t).squeeze(1)

    def reorder(self, idx):
        for c in self.caches:
            c["k"], c["v"] = c["k"][idx], c["v"][idx]


def _stepper(model, *a):
    return (_LSTMStepper if hasattr(model, "decoder") else _TransformerStepper)(model, *a)


class EnsembleModel:
    def __init__(self, models, weights=None, avg: str = "prob", mbr: bool = False):
        """avg="prob": weighted mean of the probabilities. avg="geometric": weighted mean of the log-probabilities
        (renormalised), so a confident model counts more."""
        w = torch.tensor([float(x) for x in (weights or [1.0] * len(models))])
        if len(w) != len(models) or (w < 0).any() or w.sum() <= 0:
            raise ValueError("need one non-negative weight per model")
        if avg not in ("prob", "geometric"):
            raise ValueError("avg must be prob or geometric")
        w = w / w.sum()
        self.models, self.avg, self.w, self.logw = list(models), avg, w.tolist(), torch.log(w).tolist()
        self.mbr = mbr                   # beam: pick the candidate closest to the others (minimum Bayes risk)

    def eval(self):
        for m in self.models:
            m.eval()
        return self

    @torch.no_grad()
    def greedy(self, src, src_len, max_out):
        return self.beam(src, src_len, max_out, k=1)

    @torch.no_grad()
    def beam(self, src, src_len, max_out, k=3, len_pen=1.0):
        """Same search and ranking as the single models' beam(): logprob / length**len_pen."""
        B, dev = src.size(0), src.device
        steppers = [_stepper(m, src, src_len, k) for m in self.models]
        scores = torch.full((B, k), NEG, device=dev)
        scores[:, 0] = 0.0
        scores = scores.view(-1)
        done = torch.zeros(B * k, dtype=torch.bool, device=dev)
        lengths = torch.zeros(B * k, device=dev)
        toks = torch.empty(B * k, 0, dtype=torch.long, device=dev)
        y = torch.full((B * k, 1), BOS, dtype=torch.long, device=dev)
        base = (torch.arange(B, device=dev) * k).unsqueeze(1)
        for t in range(max_out):
            lps = [torch.log_softmax(s.step(y, t).float(), -1) for s in steppers]
            if self.avg == "prob":       # log of the weighted average probability
                logp = torch.logsumexp(torch.stack([lp + w for lp, w in zip(lps, self.logw)]), 0)
            else:                        # weighted average log-probability, renormalised
                logp = torch.log_softmax(sum(lp * w for lp, w in zip(lps, self.w)), -1)
            V = logp.size(-1)
            logp[done] = NEG
            logp[done, PAD] = 0.0
            top, idx = (scores.unsqueeze(1) + logp).view(B, k * V).topk(k, dim=1)
            flat = (base + idx // V).view(-1)
            tok = (idx % V).view(-1)
            if k > 1:
                for s in steppers:
                    s.reorder(flat)
            toks = torch.cat([toks[flat], tok.unsqueeze(1)], dim=1)
            prev_done = done[flat]
            lengths = lengths[flat] + (~prev_done).float()
            done = prev_done | tok.eq(EOS)
            scores = top.view(-1)
            y = tok.unsqueeze(1)
            if bool(done.all()):
                break
        norm = (scores / lengths.clamp(min=1).pow(len_pen)).view(B, k)
        norm = norm.masked_fill(~done.view(B, k), NEG)
        norm = torch.where(done.view(B, k).any(1, keepdim=True), norm, scores.view(B, k))
        if self.mbr and k > 1:
            return toks[self._mbr_pick(toks.view(B, k, -1), scores.view(B, k), done.view(B, k), norm) + base.squeeze(1)]
        return toks[norm.argmax(1) + base.squeeze(1)]

    @staticmethod
    def _mbr_pick(toks, scores, done, norm):
        """For every input, the beam candidate with the smallest expected edit distance to the other candidates,
        each weighted by its probability (exp of its total log-probability). Falls back to the best score."""
        from rapidfuzz.distance import Levenshtein
        B, k, _ = toks.shape
        t, s, d = toks.tolist(), scores.float().cpu(), done.cpu()
        pick = norm.argmax(1).tolist()
        for b in range(B):
            ok = [i for i in range(k) if d[b, i]]
            if len(ok) < 2:
                continue
            p = torch.softmax(s[b, ok], 0).tolist()
            seqs = []
            for i in ok:
                row = t[b][i]
                seqs.append(row[:row.index(EOS)] if EOS in row else row)
            risk = [sum(pj * Levenshtein.distance(a, c) for pj, c in zip(p, seqs)) for a in seqs]
            pick[b] = ok[min(range(len(ok)), key=lambda j: (risk[j], -p[j]))]
        return torch.tensor(pick, device=toks.device)


def main():
    from metrics import evaluate
    from predict import load_model
    from train_bilstm import clean_cer, load_dev, transliterate_lines
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--ckpt", default="", help="default best.pt, then weights.pt")
    ap.add_argument("--lines", type=int, default=5000, help="size of the dev sample")
    ap.add_argument("--seed", type=int, default=7, help="not 1: best.pt was chosen on the seed-1 sample")
    ap.add_argument("--beam", type=int, default=3)
    ap.add_argument("--only_all", action="store_true", help="only the combination of all runs")
    ap.add_argument("--full", action="store_true", help="then score the best system on the whole dev set")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {}
    for r in args.runs:
        models[r], vs, vt, max_len = load_model(r, args.ckpt, device)

    def score(names, dev):
        t0 = time.time()
        m = EnsembleModel([models[n] for n in names]) if len(names) > 1 else models[names[0]]
        src, refs = dev.Franco_norm.tolist(), dev.Egyptian.tolist()
        preds = transliterate_lines(m, src, vs, vt, device, max_len, beam=args.beam)
        res = evaluate(preds, refs)
        res["cer_clean"], _ = clean_cer(src, preds, refs)
        row = {"system": "+".join(names), "lines": len(dev), "beam": args.beam, "cer": round(res["cer"], 5),
               "cer_clean": round(res["cer_clean"], 5), "wer": round(res["wer"], 5), "em": round(res["em"], 2),
               "seconds": round(time.time() - t0)}
        print(json.dumps(row), flush=True)
        path = os.path.join(ROOT, "results", "ensemble.csv")
        new = not os.path.exists(path)
        with open(path, "a", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, row.keys())
            if new:
                w.writeheader()
            w.writerow(row)
        return res, preds, refs

    sizes = [len(args.runs)] if args.only_all else range(1, len(args.runs) + 1)
    systems = [c for n in sizes for c in itertools.combinations(args.runs, n)]
    best = systems[0]
    if len(systems) > 1:
        dev = load_dev(args.lines, seed=args.seed)
        print(f"{len(systems)} systems on {len(dev):,} dev lines", flush=True)
        best = min(systems, key=lambda c: score(c, dev)[0]["cer"])
        print("BEST: " + " ".join(best), flush=True)
    if args.full or len(systems) == 1:
        from leaderboard import log_result
        dev = load_dev() if args.full else load_dev(args.lines, seed=args.seed)
        res, preds, refs = score(best, dev)
        if args.full:
            log_result("ENS_" + "+".join(best), json.dumps({"runs": best, "beam": args.beam}), res, dev.ID.tolist(),
                       preds, refs, notes=f"joint decoding, full dev v2; cer_clean={res['cer_clean']:.5f}")


if __name__ == "__main__":
    main()
