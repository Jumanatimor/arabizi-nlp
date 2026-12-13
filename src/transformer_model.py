"""Character-level Transformer encoder-decoder (Franco -> Egyptian Arabic).

Same interface as train_bilstm.Seq2SeqBiLSTM (forward / greedy / beam), so train_bilstm.py trains, evaluates
and decodes it unchanged (select it with --arch transformer).

    pre-LayerNorm layers (stable without a long warmup), sinusoidal positions (no length limit),
    scaled_dot_product_attention (fused kernels under fp16), key/value cache for decoding
    (each new character costs one decoder step, not a re-run over the whole prefix).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from char_data import BOS, EOS, PAD


def sinusoid(n_pos: int, d: int, device) -> torch.Tensor:
    pos = torch.arange(n_pos, device=device, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / d))
    pe = torch.zeros(n_pos, d, device=device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class SelfAttention(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.h, self.dk, self.p = heads, d // heads, dropout
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)

    def forward(self, x, mask=None, causal=False, cache=None):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)   # each (B, h, T, dk)
        if cache is not None:                    # incremental decoding: append this step's keys/values
            if "k" in cache:
                k, v = torch.cat([cache["k"], k], 2), torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal and cache is None,
                                           dropout_p=self.p if self.training else 0.0)
        return self.o(y.transpose(1, 2).reshape(B, T, D))


class CrossAttention(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.h, self.dk, self.p = heads, d // heads, dropout
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.o = nn.Linear(d, d)

    def memory_kv(self, mem):
        B, S, _ = mem.shape
        k, v = self.kv(mem).view(B, S, 2, self.h, self.dk).permute(2, 0, 3, 1, 4)
        return k, v

    def forward(self, x, kv, mask):
        B, T, D = x.shape
        q = self.q(x).view(B, T, self.h, self.dk).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, kv[0], kv[1], attn_mask=mask,
                                           dropout_p=self.p if self.training else 0.0)
        return self.o(y.transpose(1, 2).reshape(B, T, D))


def feed_forward(d, ff, dropout):
    return nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, d))


class EncoderLayer(nn.Module):
    def __init__(self, d, heads, ff, dropout):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = SelfAttention(d, heads, dropout)
        self.ff = feed_forward(d, ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        x = x + self.drop(self.att(self.n1(x), mask=mask))
        return x + self.drop(self.ff(self.n2(x)))


class DecoderLayer(nn.Module):
    def __init__(self, d, heads, ff, dropout):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.self_att = SelfAttention(d, heads, dropout)
        self.cross = CrossAttention(d, heads, dropout)
        self.ff = feed_forward(d, ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mem_kv, mem_mask, cache=None):
        x = x + self.drop(self.self_att(self.n1(x), causal=True, cache=cache))
        x = x + self.drop(self.cross(self.n2(x), mem_kv, mem_mask))
        return x + self.drop(self.ff(self.n3(x)))


class Seq2SeqTransformer(nn.Module):
    def __init__(self, n_src, n_tgt, d_model=256, heads=4, enc_layers=4, dec_layers=4, ff=1024, dropout=0.1):
        super().__init__()
        self.d = d_model
        self.src_emb = nn.Embedding(n_src, d_model, padding_idx=PAD)
        self.tgt_emb = nn.Embedding(n_tgt, d_model, padding_idx=PAD)
        self.enc = nn.ModuleList(EncoderLayer(d_model, heads, ff, dropout) for _ in range(enc_layers))
        self.dec = nn.ModuleList(DecoderLayer(d_model, heads, ff, dropout) for _ in range(dec_layers))
        self.enc_norm, self.dec_norm = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, n_tgt)
        self.drop = nn.Dropout(dropout)
        self._pe = torch.empty(0)
        # embeddings are scaled by sqrt(d) in embed(); PyTorch's default N(0, 1) init would then be ~16x
        # larger than the sinusoidal positions and drown out word order. N(0, d^-0.5) keeps them comparable.
        for emb in (self.src_emb, self.tgt_emb):
            nn.init.normal_(emb.weight, std=d_model ** -0.5)
            with torch.no_grad():
                emb.weight[PAD].zero_()

    def pe(self, n, device):
        if self._pe.size(0) < n or self._pe.device != device:
            self._pe = sinusoid(max(n, 1024), self.d, device)
        return self._pe[:n]

    def embed(self, emb, ids, offset=0):
        x = emb(ids) * math.sqrt(self.d) + self.pe(offset + ids.size(1), ids.device)[offset:]
        return self.drop(x)

    def encode(self, src, src_len):
        mask = src.ne(PAD)[:, None, None, :]                       # (B, 1, 1, S), True = attend
        x = self.embed(self.src_emb, src)
        for layer in self.enc:
            x = layer(x, mask)
        mem = self.enc_norm(x)
        return [layer.cross.memory_kv(mem) for layer in self.dec], mask

    def decode(self, tgt_in, mem_kvs, mask, caches=None, offset=0):
        x = self.embed(self.tgt_emb, tgt_in, offset)
        for i, layer in enumerate(self.dec):
            x = layer(x, mem_kvs[i], mask, None if caches is None else caches[i])
        return self.out(self.dec_norm(x))

    def forward(self, src, src_len, tgt_in):
        mem_kvs, mask = self.encode(src, src_len)
        return self.decode(tgt_in, mem_kvs, mask)

    @torch.no_grad()
    def greedy(self, src, src_len, max_out):
        mem_kvs, mask = self.encode(src, src_len)
        B = src.size(0)
        caches = [{} for _ in self.dec]
        y = torch.full((B, 1), BOS, dtype=torch.long, device=src.device)
        done = torch.zeros(B, dtype=torch.bool, device=src.device)
        outs = []
        for t in range(max_out):
            y = self.decode(y, mem_kvs, mask, caches, offset=t).argmax(-1)    # (B, 1)
            y = y.masked_fill(done.unsqueeze(1), PAD)
            outs.append(y)
            done |= y.squeeze(1).eq(EOS)
            if bool(done.all()):
                break
        return torch.cat(outs, dim=1)

    @torch.no_grad()
    def beam(self, src, src_len, max_out, k=3, len_pen=1.0):
        """Batched beam search, same ranking as Seq2SeqBiLSTM.beam (logprob / length**len_pen)."""
        mem_kvs, mask = self.encode(src, src_len)
        B, dev = src.size(0), src.device
        mem_kvs = [(a.repeat_interleave(k, 0), b.repeat_interleave(k, 0)) for a, b in mem_kvs]
        mask = mask.repeat_interleave(k, 0)
        caches = [{} for _ in self.dec]
        NEG = -1e9
        scores = torch.full((B, k), NEG, device=dev)
        scores[:, 0] = 0.0
        scores = scores.view(-1)
        done = torch.zeros(B * k, dtype=torch.bool, device=dev)
        lengths = torch.zeros(B * k, device=dev)
        toks = torch.empty(B * k, 0, dtype=torch.long, device=dev)
        y = torch.full((B * k, 1), BOS, dtype=torch.long, device=dev)
        base = (torch.arange(B, device=dev) * k).unsqueeze(1)
        for t in range(max_out):
            logp = torch.log_softmax(self.decode(y, mem_kvs, mask, caches, offset=t).squeeze(1).float(), -1)
            V = logp.size(-1)
            logp[done] = NEG
            logp[done, PAD] = 0.0
            top, idx = (scores.unsqueeze(1) + logp).view(B, k * V).topk(k, dim=1)
            flat = (base + idx // V).view(-1)
            tok = (idx % V).view(-1)
            for c in caches:                     # beams were re-ordered: re-order their self-attention caches
                c["k"], c["v"] = c["k"][flat], c["v"][flat]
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
        return toks[norm.argmax(1) + base.squeeze(1)]
