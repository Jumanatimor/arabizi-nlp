"""Export weights-only copies of trained checkpoints, small enough to commit to GitHub (< 100 MiB).

best.pt / last.pt also hold the optimizer state (about 3x the size), which is only needed to RESUME training.
weights.pt keeps the model weights (unchanged, full precision), the training args and the step, so it works with
    python src/train_bilstm.py --run <run> --eval_full --ckpt weights.pt
but it cannot be used to resume training.

Usage:   python src/export_weights.py bilstm_v1 s_wide transformer_v1
Output:  models/<run>/weights.pt
"""
import argparse
import os

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--ckpt", default="best.pt")
    args = ap.parse_args()
    for run in args.runs:
        d = os.path.join(ROOT, "models", run)
        ck = torch.load(os.path.join(d, args.ckpt), map_location="cpu", weights_only=False)
        out = os.path.join(d, "weights.pt")
        torch.save({k: ck[k] for k in ("model", "args", "step", "best")}, out)
        print(f"{run}: step {ck['step']:,}, {os.path.getsize(out) / 2**20:.1f} MiB -> {out}")


if __name__ == "__main__":
    main()
