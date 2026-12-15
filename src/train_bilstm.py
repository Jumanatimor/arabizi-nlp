"""Character-level BiLSTM encoder-decoder with attention (Franco -> Egyptian Arabic).

Model
    encoder: char embedding -> 2-layer bidirectional LSTM
    decoder: char embedding -> 2-layer LSTM, initialised from the encoder's final states
    attention: Luong "general" attention on top of the decoder outputs (no input feeding, so training
               runs the decoder as one cuDNN call), then tanh(W[dec; context]) -> softmax over target chars
    --arch transformer: char Transformer encoder-decoder instead (src/transformer_model.py); same training,
               checkpoints, evaluation and beam search
Training
    teacher forcing, label-smoothed cross-entropy, AdamW, warmup + cosine LR, fp16 mixed precision,
    length-bucketed batches with a token budget (fits a 6 GB GPU), checkpoints every --eval_every steps.
    Data: data/train_norm.csv via the cache built by src/char_data.py (segments of <= --max_len chars).
Evaluation
    greedy decoding (--beam N for beam search). During training: a fixed random sample of --eval_lines dev lines (line CER).
    --eval_full: the whole dev set: line CER/WER/EM, article CER, CER on dictionary-seen vs unseen words
    (seen = in the B3 baseline dictionary), logged to results/leaderboard.csv.

Usage
    python src/char_data.py --max_len 512                         # optional: build the train cache first
    python src/train_bilstm.py --run bilstm_v1 --epochs 3          # train (resumes if the run exists)
    torchrun --standalone --nproc_per_node=2 src/train_bilstm.py --run_name X   # one model on 2 GPUs: --max_tokens is per GPU,
                                                                   # so each step sees 2x the data and an epoch has half the steps
    python src/train_bilstm.py --run bilstm_v1 --eval_full         # score best.pt on the whole dev set
    python src/train_bilstm.py --run smoke --limit 20000 --max_steps 200 --eval_every 100   # smoke test

Outputs: models/<run>/{last.pt,best.pt,args.json}, results/runs/<run>/log.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from char_data import (BOS, EOS, PAD, PairCache, build_cache, cache_path, load_vocabs,  # noqa: E402
                       segment_source, token_batches)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class Seq2SeqBiLSTM(nn.Module):
    def __init__(self, n_src, n_tgt, emb=128, enc_hidden=256, dec_hidden=512, layers=2, dropout=0.2):
        super().__init__()
        self.layers, self.dec_hidden = layers, dec_hidden
        self.src_emb = nn.Embedding(n_src, emb, padding_idx=PAD)
        self.tgt_emb = nn.Embedding(n_tgt, emb, padding_idx=PAD)
        self.encoder = nn.LSTM(emb, enc_hidden, layers, batch_first=True, bidirectional=True,
                               dropout=dropout if layers > 1 else 0)
        self.bridge_h = nn.Linear(2 * enc_hidden, dec_hidden)
        self.bridge_c = nn.Linear(2 * enc_hidden, dec_hidden)
        self.decoder = nn.LSTM(emb, dec_hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0)
        self.att_in = nn.Linear(2 * enc_hidden, dec_hidden, bias=False)   # Luong general: score = d W e
        self.combine = nn.Linear(dec_hidden + 2 * enc_hidden, dec_hidden)
        self.out = nn.Linear(dec_hidden, n_tgt)
        self.drop = nn.Dropout(dropout)

    def encode(self, src, src_len):
        x = self.drop(self.src_emb(src))
        packed = pack_padded_sequence(x, src_len.cpu(), batch_first=True, enforce_sorted=False)
        out, (h, c) = self.encoder(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=src.size(1))
        # h, c: (layers*2, B, H) -> concat directions per layer -> (layers, B, 2H) -> bridge
        B = src.size(0)
        h = h.view(self.layers, 2, B, -1).transpose(1, 2).reshape(self.layers, B, -1)
        c = c.view(self.layers, 2, B, -1).transpose(1, 2).reshape(self.layers, B, -1)
        state = (torch.tanh(self.bridge_h(h)).contiguous(), self.bridge_c(c).contiguous())
        keys = self.att_in(out)                                  # (B, S, Hd)
        mask = src.eq(PAD)                                       # (B, S)
        return out, keys, mask, state

    def attend(self, dec_out, enc_out, keys, mask):
        scores = torch.bmm(dec_out, keys.transpose(1, 2))       # (B, T, S)
        scores = scores.float().masked_fill(mask.unsqueeze(1), -1e4)
        att = torch.softmax(scores, dim=-1).to(enc_out.dtype)
        ctx = torch.bmm(att, enc_out)                            # (B, T, 2He)
        h = torch.tanh(self.combine(torch.cat([dec_out, ctx], dim=-1)))
        return self.out(self.drop(h))                            # (B, T, V)

    def forward(self, src, src_len, tgt_in):
        enc_out, keys, mask, state = self.encode(src, src_len)
        dec_out, _ = self.decoder(self.drop(self.tgt_emb(tgt_in)), state)
        return self.attend(dec_out, enc_out, keys, mask)

    @torch.no_grad()
    def greedy(self, src, src_len, max_out):
        enc_out, keys, mask, state = self.encode(src, src_len)
        B = src.size(0)
        y = torch.full((B, 1), BOS, dtype=torch.long, device=src.device)
        done = torch.zeros(B, dtype=torch.bool, device=src.device)
        outs = []
        for _ in range(max_out):
            dec_out, state = self.decoder(self.tgt_emb(y), state)
            logits = self.attend(dec_out, enc_out, keys, mask)
            y = logits.argmax(-1)                                # (B, 1)
            y = y.masked_fill(done.unsqueeze(1), PAD)
            outs.append(y)
            done |= y.squeeze(1).eq(EOS)
            if bool(done.all()):
                break
        return torch.cat(outs, dim=1)

    @torch.no_grad()
    def beam(self, src, src_len, max_out, k=3, len_pen=1.0):
        """Batched beam search. Final hypotheses are ranked by logprob / length**len_pen.
        Returns (B, T) token ids (EOS-terminated, PAD after), same format as greedy()."""
        enc_out, keys, mask, (h, c) = self.encode(src, src_len)
        B, dev = src.size(0), src.device
        enc_out, keys, mask = (t.repeat_interleave(k, 0) for t in (enc_out, keys, mask))
        h, c = h.repeat_interleave(k, 1), c.repeat_interleave(k, 1)
        NEG = -1e9
        scores = torch.full((B, k), NEG, device=dev)
        scores[:, 0] = 0.0                                       # only beam 0 is live at t=0
        scores = scores.view(-1)
        done = torch.zeros(B * k, dtype=torch.bool, device=dev)
        lengths = torch.zeros(B * k, device=dev)
        toks = torch.empty(B * k, 0, dtype=torch.long, device=dev)
        y = torch.full((B * k, 1), BOS, dtype=torch.long, device=dev)
        base = (torch.arange(B, device=dev) * k).unsqueeze(1)
        for _ in range(max_out):
            dec_out, (h, c) = self.decoder(self.tgt_emb(y), (h, c))
            logp = torch.log_softmax(self.attend(dec_out, enc_out, keys, mask).squeeze(1).float(), -1)
            V = logp.size(-1)
            # a finished beam may only extend with PAD at no cost (keeps its score, frees no slot)
            logp[done] = NEG
            logp[done, PAD] = 0.0
            cand = (scores.unsqueeze(1) + logp).view(B, k * V)
            top, idx = cand.topk(k, dim=1)
            flat = (base + idx // V).view(-1)
            tok = (idx % V).view(-1)
            h, c = h[:, flat], c[:, flat]
            toks = torch.cat([toks[flat], tok.unsqueeze(1)], dim=1)
            prev_done = done[flat]
            lengths = lengths[flat] + (~prev_done).float()
            done = prev_done | tok.eq(EOS)
            scores = top.view(-1)
            y = tok.unsqueeze(1)
            if bool(done.all()):
                break
        norm = (scores / lengths.clamp(min=1).pow(len_pen)).view(B, k)
        norm = norm.masked_fill(~done.view(B, k), NEG)           # prefer finished hypotheses
        norm = torch.where(done.view(B, k).any(1, keepdim=True), norm, scores.view(B, k))
        best = norm.argmax(1) + base.squeeze(1)
        return toks[best]


# ---------------------------------------------------------------------------
# Batching
# ---------------------------------------------------------------------------
def make_batch(cache: PairCache, idx, device):
    srcs, tgts = zip(*(cache.pair(i) for i in idx))
    B = len(idx)
    S = max(len(s) for s in srcs)
    T = max(len(t) for t in tgts) + 1
    src = np.zeros((B, S), dtype=np.int64)
    tin = np.zeros((B, T), dtype=np.int64)
    tout = np.zeros((B, T), dtype=np.int64)
    sl = np.zeros(B, dtype=np.int64)
    for k, (s, t) in enumerate(zip(srcs, tgts)):
        src[k, :len(s)] = s
        sl[k] = max(1, len(s))
        tin[k, 0] = BOS
        tin[k, 1:len(t) + 1] = t
        tout[k, :len(t)] = t
        tout[k, len(t)] = EOS
    pin = device.type == "cuda"                  # pinned memory needs a GPU (CPU is for smoke tests)
    to = lambda a: (torch.from_numpy(a).pin_memory() if pin else torch.from_numpy(a)).to(device, non_blocking=True)  # noqa: E731
    return to(src), torch.from_numpy(sl), to(tin), to(tout)


# ---------------------------------------------------------------------------
# Inference on raw (normalized) source lines
# ---------------------------------------------------------------------------
@torch.no_grad()
def transliterate_lines(model, lines, vs, vt, device, max_len, max_tokens=24000, beam=1, len_pen=1.0):
    """Normalized Franco lines -> Arabic lines. Long lines are cut with segment_source and re-joined.
    beam=1 is greedy decoding; beam>1 uses beam search (the batch shrinks by the beam size)."""
    model.eval()
    max_tokens = max(1, max_tokens // beam)
    pieces, owner = [], []
    for li, line in enumerate(lines):
        for p in segment_source(line, max_len):
            if p.strip():
                pieces.append(p)
                owner.append(li)
    order = sorted(range(len(pieces)), key=lambda i: len(pieces[i]))
    outs = [""] * len(pieces)
    k = 0
    while k < len(order):
        # batch size from the longest piece the batch could contain (pieces are sorted by length)
        n = max(1, min(512, max_tokens // (len(pieces[order[min(k + 511, len(order) - 1)]]) + 2)))
        batch = order[k:k + n]
        S = max(len(pieces[i]) for i in batch)
        src = np.zeros((len(batch), S), dtype=np.int64)
        sl = np.zeros(len(batch), dtype=np.int64)
        for r, i in enumerate(batch):
            ids = vs.encode(pieces[i])
            src[r, :len(ids)] = ids
            sl[r] = max(1, len(ids))
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            s_t, l_t, max_out = torch.from_numpy(src).to(device), torch.from_numpy(sl), int(S * 1.3) + 10
            y = (model.greedy(s_t, l_t, max_out) if beam <= 1
                 else model.beam(s_t, l_t, max_out, k=beam, len_pen=len_pen))
        y = y.cpu().numpy()
        for r, i in enumerate(batch):
            outs[i] = vt.decode(y[r])
        k += len(batch)
    res = [[] for _ in lines]
    for i, li in enumerate(owner):
        res[li].append(outs[i])
    return [" ".join(r) for r in res]


def load_dev(n=None, seed=0):
    import pandas as pd
    df = pd.read_csv(os.path.join(ROOT, "data", "dev_norm.csv"), dtype=str, keep_default_na=False)
    if n and n < len(df):
        df = df.sample(n=n, random_state=seed).sort_index()
    return df


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def lr_at(step, args, total):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    p = min(1.0, (step - args.warmup) / max(1, total - args.warmup))
    return args.lr * (args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * p)))


ARCH_KEYS = {"bilstm": ["emb", "enc_hidden", "dec_hidden", "layers"],
             "transformer": ["d_model", "heads", "enc_layers", "dec_layers", "ff"]}


def build_model(args, vs, vt):
    arch = getattr(args, "arch", "bilstm")           # checkpoints from before --arch existed are BiLSTMs
    if arch == "transformer":
        from transformer_model import Seq2SeqTransformer
        return Seq2SeqTransformer(len(vs), len(vt), args.d_model, args.heads, args.enc_layers, args.dec_layers,
                                  args.ff, args.dropout)
    return Seq2SeqBiLSTM(len(vs), len(vt), args.emb, args.enc_hidden, args.dec_hidden, args.layers, args.dropout)


def keep_awake(on: bool):
    """Windows: ask the OS not to sleep while training runs (no power settings are changed;
    normal sleep returns when the process ends). Closing the lid can still sleep the laptop."""
    if sys.platform == "win32":
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))


def hard_exit(code: int = 0):
    """Windows: end the process without DLL teardown. After a multi-layer cuDNN LSTM has run in train mode,
    the normal exit aborts inside DLL unload (0xC0000409 in ucrtbase.dll; torch 2.15+cu132, cuDNN 9.26),
    even with os._exit, which turns every finished run into a 'crash'. Call only once all files are closed."""
    sys.stdout.flush(); sys.stderr.flush()
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32")
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
        k32.TerminateProcess(k32.GetCurrentProcess(), code)
    sys.exit(code)


def setup_distributed():
    """(rank, world, device). Started with torchrun: one process per GPU. Otherwise: a single process."""
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world == 1:
        return 0, 1, torch.device("cuda" if torch.cuda.is_available() else "cpu")
    import datetime
    rank, local = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.set_device(local)
    # long timeout: the other processes wait while rank 0 builds the cache or scores the dev sample
    torch.distributed.init_process_group("nccl" if cuda else "gloo", timeout=datetime.timedelta(hours=2))
    if rank != 0:
        sys.stdout = open(os.devnull, "w")       # only rank 0 prints
    return rank, world, torch.device("cuda", local) if cuda else torch.device("cpu")


def train(args):
    from metrics import evaluate
    keep_awake(True)
    rank, world, device = setup_distributed()
    main_proc = rank == 0
    if device.type != "cuda":
        print("WARNING: no CUDA GPU found, training on CPU will be very slow")
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    vs, vt = load_vocabs()
    path = cache_path(args.max_len, args.train_split) + (f"_n{args.limit}" if args.limit else "")
    if main_proc and not os.path.exists(os.path.join(path, "meta.json")):
        print(f"building train cache {path} ...")
        build_cache(args.max_len, args.train_split, args.limit)
    if world > 1:
        torch.distributed.barrier()
    cache = PairCache(path)
    keep = np.nonzero((cache.src_len > 0) & (cache.tgt_len > 0) & (cache.tgt_len <= int(1.5 * args.max_len)))[0]
    print(f"train segments: {len(cache):,} ({len(keep):,} kept), cache meta: {cache.meta}")

    init = None
    if args.init_from and not os.path.exists(os.path.join(ROOT, "models", args.run, "last.pt")):
        # fine-tuning: start from a trained model (its architecture is taken from the checkpoint)
        init = torch.load(args.init_from, map_location="cpu", weights_only=False)
        args.arch = init["args"].get("arch", "bilstm")
        for k in ARCH_KEYS[args.arch] + ["dropout"]:
            setattr(args, k, init["args"][k])
    model = build_model(args, vs, vt).to(device)
    if init is not None:
        model.load_state_dict(init["model"])     # 16-bit weights.pt is copied into the 32-bit model
        print(f"initialised from {args.init_from} (step {init.get('step', '?')})")
        del init
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: {args.arch}, parameters: {n_params / 1e6:.2f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    model_dir = os.path.join(ROOT, "models", args.run)
    log_dir = os.path.join(ROOT, "results", "runs", args.run)
    os.makedirs(model_dir, exist_ok=True); os.makedirs(log_dir, exist_ok=True)
    if main_proc:
        with open(os.path.join(model_dir, "args.json"), "w", encoding="utf-8") as fh:
            json.dump({**vars(args), "gpus": world}, fh, indent=2)

    lengths =np.maximum(cache.src_len, cache.tgt_len)
    epoch_batches = len(token_batches(lengths[keep], args.max_tokens, np.random.default_rng(0))) // world
    total = args.max_steps or epoch_batches * args.epochs
    step, epoch, batch_in_epoch, best, elapsed_prev = 0, 0, 0, float("inf"), 0.0
    last_ckpt = os.path.join(model_dir, "last.pt")
    if os.path.exists(last_ckpt) and not args.restart:
        ck = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        step, epoch, batch_in_epoch, best = ck["step"], ck["epoch"], ck["batch_in_epoch"], ck["best"]
        elapsed_prev = ck.get("elapsed_h", 0.0)
        if "rng" in ck:                          # dropout RNG, so a resumed run continues the same stream
            torch.set_rng_state(ck["rng"]["torch"].cpu())
            if device.type == "cuda" and ck["rng"].get("cuda") is not None:
                torch.cuda.set_rng_state(ck["rng"]["cuda"].cpu())
        print(f"resumed from step {step} (epoch {epoch}, batch {batch_in_epoch}, best dev CER {best:.4f}, "
              f"{elapsed_prev:.2f} h already trained)")
    print(f"{epoch_batches:,} steps per epoch, {total:,} steps planned, {world} process(es)")
    net = model                                  # what the training step calls; `model` is used for saving and decoding
    if world > 1:
        net = torch.nn.parallel.DistributedDataParallel(model)   # averages the gradients over the processes
        if rank:
            torch.manual_seed(args.seed + 1000 * rank + step)    # different dropout masks per process

    dev = load_dev(args.eval_lines, seed=1)
    dev_src, dev_ref = dev.Franco_norm.tolist(), dev.Egyptian.tolist()
    logf = open(os.path.join(log_dir, "log.jsonl") if main_proc else os.devnull, "a", encoding="utf-8")

    def save(name):
        """Atomic: write to a temp file, then rename over the old checkpoint, so a crash mid-save
        never leaves a corrupt last.pt / best.pt behind."""
        if not main_proc:
            return
        final = os.path.join(model_dir, name)
        tmp = final + ".tmp"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                    "step": step, "epoch": epoch, "batch_in_epoch": batch_in_epoch, "best": best,
                    "elapsed_h": (time.time() - t_start) / 3600,
                    "rng": {"torch": torch.get_rng_state(),
                            "cuda": torch.cuda.get_rng_state() if device.type == "cuda" else None},
                    "args": vars(args)}, tmp)
        os.replace(tmp, final)

    t_session = time.time()
    t_start, t_log = t_session - elapsed_prev * 3600, t_session
    tok_count, loss_sum, n_sum = 0, 0.0, 0
    stop = step >= total                         # resumed a finished run: don't train extra steps
    while not stop:
        batches = token_batches(lengths[keep], args.max_tokens, np.random.default_rng(args.seed + epoch))
        # every step uses `world` batches, one per process. batch_in_epoch counts batches (not steps), so a run
        # can resume with a different number of GPUs. A last incomplete group of batches is skipped.
        for bi in range(batch_in_epoch, len(batches) - world + 1, world):
            b = batches[bi + rank]
            batch_in_epoch = bi + world
            model.train()
            src, sl, tin, tout = make_batch(cache, keep[b], device)
            for g in opt.param_groups:
                g["lr"] = lr_at(step, args, total)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                logits = net(src, sl, tin)
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), tout.view(-1),
                                   ignore_index=PAD, label_smoothing=args.label_smoothing)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            scaler.step(opt); scaler.update()
            n_tok = int(tout.ne(PAD).sum())
            loss_sum += float(loss.detach()) * n_tok; n_sum += n_tok; tok_count += int(src.ne(PAD).sum())
            step += 1

            if step % args.log_every == 0:
                dt = time.time() - t_log
                rec = {"step": step, "epoch": epoch, "loss": loss_sum / max(1, n_sum), "lr": opt.param_groups[0]["lr"],
                       "src_tok_per_s": world * tok_count / dt, "elapsed_h": (time.time() - t_start) / 3600,
                       "gpu_mem_gb": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0}
                eta = (total - step) * dt / args.log_every / 3600
                print(f"step {step:,}/{total:,} ep {epoch} loss {rec['loss']:.4f} lr {rec['lr']:.2e} "
                      f"{rec['src_tok_per_s']:,.0f} tok/s mem {rec['gpu_mem_gb']:.1f}GB eta {eta:.1f}h", flush=True)
                logf.write(json.dumps(rec) + "\n"); logf.flush()
                t_log, tok_count, loss_sum, n_sum = time.time(), 0, 0.0, 0

            if not main_proc:
                pass                             # rank 0 scores and saves; the others wait at the next step
            elif step % args.eval_every == 0 or step == total:
                preds = transliterate_lines(model, dev_src, vs, vt, device, args.max_len)
                res = evaluate(preds, dev_ref)
                improved = res["cer"] < best
                best = min(best, res["cer"])
                res["cer_clean"], _ = clean_cer(dev_src, preds, dev_ref)
                rec = {"step": step, "epoch": epoch, "dev_sample_cer": res["cer"],
                       "dev_sample_cer_clean": res["cer_clean"], "dev_sample_wer": res["wer"],
                       "dev_sample_em": res["em"], "best": best}
                print(f"  dev ({len(dev_ref)} lines): CER {res['cer']:.4f} (clean lines {res['cer_clean']:.4f}) WER {res['wer']:.4f} "
                      f"EM {res['em']:.2f}%{'  *best*' if improved else ''}", flush=True)
                print(f"    src: {dev_src[0][:120]}\n    hyp: {preds[0][:120]}\n    ref: {dev_ref[0][:120]}")
                logf.write(json.dumps(rec) + "\n"); logf.flush()
                save("last.pt")
                if improved:
                    save("best.pt")
            elif args.save_every and step % args.save_every == 0:
                save("last.pt")                  # crash insurance between dev checks

            out_of_time = False
            if args.max_hours and step % 50 == 0:       # all processes must stop at the same step
                flag = torch.tensor([float(time.time() - t_session > args.max_hours * 3600)], device=device)
                if world > 1:
                    torch.distributed.broadcast(flag, 0)
                out_of_time = bool(flag.item())
            if step >= total or out_of_time:
                stop = True
                break
        else:
            epoch += 1
            batch_in_epoch = 0
    save("last.pt")
    logf.close()
    if world > 1:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()
    print(f"finished at step {step}, best dev-sample CER {best:.4f}. Models in {model_dir}")


def clean_cer(src, preds, refs):
    """CER on the lines whose reference really is a transliteration of the source (src/filter_train.py).
    The line choice depends on the data only, so it is the same for every model. Returns (cer, share of lines)."""
    from filter_train import MIN_SIM, pair_similarity
    from metrics import cer
    k = [i for i, (f, e) in enumerate(zip(src, refs)) if pair_similarity(f, e) >= MIN_SIM]
    return cer([preds[i] for i in k], [refs[i] for i in k]), len(k) / max(1, len(refs))


# ---------------------------------------------------------------------------
# Full dev evaluation
# ---------------------------------------------------------------------------
def eval_full(args):
    from baseline import Transliterator, BEST_MODEL, split_token, _HAS_LETTER
    from leaderboard import log_result
    from metrics import char_errors, evaluate, levenshtein
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vs, vt = load_vocabs()
    ck_path = os.path.join(ROOT, "models", args.run, args.ckpt)
    ck = torch.load(ck_path, map_location=device, weights_only=False)
    margs = argparse.Namespace(**ck["args"])
    arch = ck["args"].get("arch", "bilstm")
    model = build_model(margs, vs, vt).to(device)
    model.load_state_dict(ck["model"])
    if args.eval_sample:     # quick: the same fixed dev sample used during training; nothing is logged
        dev = load_dev(args.eval_lines, seed=1)
        from metrics import evaluate as _ev
        for b in args.beam_list or [args.beam]:
            t0 = time.time()
            preds = transliterate_lines(model, dev.Franco_norm.tolist(), vs, vt, device, margs.max_len,
                                        beam=b, len_pen=args.len_pen)
            r = _ev(preds, dev.Egyptian.tolist())
            cc, _ = clean_cer(dev.Franco_norm.tolist(), preds, dev.Egyptian.tolist())
            print(json.dumps({"run": args.run, "ckpt": args.ckpt, "step": ck["step"], "beam": b,
                              "len_pen": args.len_pen, "lines": len(dev), "cer": round(r["cer"], 5),
                              "cer_clean": round(cc, 5),
                              "wer": round(r["wer"], 5), "em": round(r["em"], 3),
                              "seconds": round(time.time() - t0)}), flush=True)
        return
    dev = load_dev()
    t0 = time.time()
    preds = transliterate_lines(model, dev.Franco_norm.tolist(), vs, vt, device, margs.max_len,
                                beam=args.beam, len_pen=args.len_pen)
    refs = dev.Egyptian.tolist()
    print(f"decoded {len(preds):,} dev lines in {time.time() - t0:.0f}s")
    res = evaluate(preds, refs)
    res["cer_clean"], res["clean_share"] = clean_cer(dev.Franco_norm.tolist(), preds, refs)
    # article CER: dev lines grouped by article, joined with "\n" (same as data/dev_articles.csv)
    arts_p, arts_r = {}, {}
    for rid, p, r in zip(dev.ID, preds, refs):
        arts_p.setdefault(rid, []).append(p); arts_r.setdefault(rid, []).append(r)
    ce = char_errors(["\n".join(v) for v in arts_p.values()], ["\n".join(arts_r[k]) for k in arts_p])
    res["article_cer"] = sum(d for d, _ in ce) / max(1, sum(n for _, n in ce))
    # seen / unseen words w.r.t. the B3 dictionary (same definition as baseline.evaluate_system)
    if os.path.exists(BEST_MODEL):
        b3 = Transliterator.load(BEST_MODEL)
        err = {"seen_d": 0, "seen_n": 0, "unseen_d": 0, "unseen_n": 0}
        for f, p, r in zip(dev.Franco_norm, preds, refs):
            _, seen = b3.predict_line(f, normalized=True, return_seen=True)
            pt, rt = p.split(), r.split()
            if len(pt) == len(rt) == len(seen):
                for a, b, s in zip(pt, rt, seen):
                    k = "seen" if s else "unseen"
                    err[k + "_d"] += levenshtein(a, b); err[k + "_n"] += len(b)
        res["cer_seen_words"] = err["seen_d"] / max(1, err["seen_n"])
        res["cer_unseen_words"] = err["unseen_d"] / max(1, err["unseen_n"])
    print(json.dumps({k: round(v, 5) if isinstance(v, float) else v for k, v in res.items()}, indent=2))
    name = args.system_name or f"{'Transformer' if arch == 'transformer' else 'BiLSTM'}_{args.run}"
    dec = "greedy" if args.beam <= 1 else f"beam {args.beam}, len_pen {args.len_pen}"
    notes = (f"line-level dev v2, {dec}; cer_clean={res['cer_clean']:.5f}; article_cer={res['article_cer']:.5f}; "
             f"cer_seen={res.get('cer_seen_words', float('nan')):.4f}; "
             f"cer_unseen={res.get('cer_unseen_words', float('nan')):.4f}; step={ck['step']}")
    cfg = {"arch": arch, **{k: ck["args"][k] for k in ARCH_KEYS[arch] + ["dropout", "max_len", "max_tokens", "lr",
                                                                       "label_smoothing"]}}
    log_result(name, json.dumps(cfg), res, dev.ID.tolist(), preds, refs, notes=notes)
    print(f"logged {name} to results/leaderboard.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", "--run_name", default="bilstm_v1", help="with torchrun use --run_name (torchrun rejects --run)")
    # model
    ap.add_argument("--arch", choices=["bilstm", "transformer"], default="bilstm")
    # BiLSTM
    ap.add_argument("--emb", type=int, default=128)
    ap.add_argument("--enc_hidden", type=int, default=256, help="per direction")
    ap.add_argument("--dec_hidden", type=int, default=512)
    ap.add_argument("--layers", type=int, default=2)
    # Transformer (--arch transformer)
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--enc_layers", type=int, default=4)
    ap.add_argument("--dec_layers", type=int, default=4)
    ap.add_argument("--ff", type=int, default=1024)
    # both
    ap.add_argument("--dropout", type=float, default=0.2)
    # data
    ap.add_argument("--max_len", type=int, default=512, help="max source characters per training segment")
    ap.add_argument("--train_split", default="train",
                    help="train on data/<name>_norm.csv; train_filtered = without bad pairs (src/filter_train.py)")
    ap.add_argument("--limit", type=int, default=None, help="use only the first N train lines")
    ap.add_argument("--max_tokens", type=int, default=16000, help="padded tokens per batch (per GPU)")
    # optimisation
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max_steps", type=int, default=0, help="overrides --epochs if > 0")
    ap.add_argument("--max_hours", type=float, default=0, help="stop this session after this many hours, saving last.pt (0 = no limit)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min_lr_ratio", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--label_smoothing", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--restart", action="store_true", help="ignore an existing last.pt")
    ap.add_argument("--init_from", default="", help="fine-tune: start from this checkpoint's weights (fresh optimizer)")
    # logging / eval
    ap.add_argument("--log_every", type=int, default=200)
    ap.add_argument("--eval_every", type=int, default=5000)
    ap.add_argument("--eval_lines", type=int, default=2000)
    ap.add_argument("--save_every", type=int, default=1000,
                    help="also save last.pt every N steps between dev checks (0 = only at dev checks)")
    ap.add_argument("--eval_full", action="store_true")
    ap.add_argument("--eval_sample", action="store_true",
                    help="score --ckpt on the fixed --eval_lines dev sample (no leaderboard entry)")
    ap.add_argument("--beam", type=int, default=1, help="1 = greedy; >1 = beam search (eval only)")
    ap.add_argument("--beam_list", type=int, nargs="*", default=None, help="--eval_sample: try several beams")
    ap.add_argument("--len_pen", type=float, default=1.0,
                    help="beam length normalisation exponent (1.0 best on the dev sample: beam 3 CER 0.0707 "
                         "vs 0.0718 at 0.0 and 0.0711 at 0.6, bilstm_v1)")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--system_name", default="")
    args = ap.parse_args()
    if args.eval_full or args.eval_sample:
        eval_full(args)
    else:
        train(args)
    hard_exit(0)


if __name__ == "__main__":
    main()
