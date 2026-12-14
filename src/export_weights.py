"""Export weights-only copies of trained checkpoints, small enough to commit to GitHub (< 100 MiB).

best.pt / last.pt also hold the optimizer state (about 3x the size), which is only needed to RESUME training.
weights.pt keeps the model weights (unchanged, full precision), the training args and the step, so it works with
    python src/train_bilstm.py --run <run> --eval_full --ckpt weights.pt
but it cannot be used to resume training.
--half stores 16-bit numbers (half the size): needed for the 27M and 47M Transformers, which are over 100 MiB otherwise.
The weights go back to 32 bits when the model is loaded.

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
    ap.add_argument("--half", action="store_true", help="store 16-bit weights (half the size)")
    args = ap.parse_args()
    for run in args.runs:
        d = os.path.join(ROOT, "models", run)
        ck = torch.load(os.path.join(d, args.ckpt), map_location="cpu", weights_only=False)
        out = os.path.join(d, "weights.pt")
        if args.half:
            ck["model"] = {k: v.half() if v.is_floating_point() else v for k, v in ck["model"].items()}
        torch.save({k: ck[k] for k in ("model", "args", "step", "best")}, out)
        if os.path.getsize(out) > 100 * 2**20:
            print(f"WARNING: {run} is over GitHub's 100 MiB limit; use --half")
        print(f"{run}: step {ck['step']:,}, {os.path.getsize(out) / 2**20:.1f} MiB -> {out}")


if __name__ == "__main__":
    main()
