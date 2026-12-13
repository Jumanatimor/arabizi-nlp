"""Short-budget hyperparameter sweep for the char BiLSTM (src/train_bilstm.py).

Every run trains for the same --steps with its own full warmup + cosine schedule (so no run is cut off at a
high learning rate), and is scored on the fixed 2,000-line dev sample that train_bilstm.py uses
(seed 1; on bilstm_v1 it matched the full dev set to 0.0001 CER). The reference run `s_base` repeats the
bilstm_v1 settings at the same budget; compare every other run to it, not to bilstm_v1's 3-epoch score.
Caveat: a short budget favours settings that learn fast; re-check the winner with a full-length run.

Runs are sequential (one GPU) and resumable: re-running skips finished runs and resumes a half-done one
from models/<run>/last.pt (saved atomically every --save_every=1000 steps, ~3 min). A run that crashes is
re-launched up to --retries times; each re-launch resumes from its checkpoint.

Usage:   python src/sweep_bilstm.py                    # all runs
         python src/sweep_bilstm.py --only s_base s_wide
Output:  models/<run>/, results/runs/<run>/, results/sweep_bilstm.csv
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# name -> overrides of the train_bilstm.py defaults (= bilstm_v1 settings)
RUNS = [
    ("s_base", {}),                                                    # reference
    ("s_wide", {"emb": 256, "enc_hidden": 384, "dec_hidden": 768}),    # capacity: width
    ("s_deep", {"layers": 3}),                                         # capacity: depth
    ("s_drop1", {"dropout": 0.1}),                                     # no overfitting seen in v1
    ("s_lr2", {"lr": 2e-3}),                                           # optimisation
]


def summarize(name, kw, steps):
    log = os.path.join(ROOT, "results", "runs", name, "log.jsonl")
    if not os.path.exists(log):
        return None
    evals, losses, hours = [], [], 0.0
    with open(log, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if "dev_sample_cer" in r:
                evals.append(r)
            elif "loss" in r:
                losses.append(r["loss"]); hours = r["elapsed_h"]
    if not evals:
        return None
    best = min(evals, key=lambda r: r["dev_sample_cer"])
    return {"run": name, "overrides": json.dumps(kw), "steps_done": evals[-1]["step"], "steps": steps,
            "finished": evals[-1]["step"] >= steps, "best_step": best["step"],
            "dev_sample_cer": round(best["dev_sample_cer"], 5), "dev_sample_wer": round(best["dev_sample_wer"], 5),
            "dev_sample_em": best["dev_sample_em"], "final_cer": round(evals[-1]["dev_sample_cer"], 5),
            "final_train_loss": round(losses[-1], 4) if losses else None, "hours": round(hours, 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--eval_every", type=int, default=5000)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--retries", type=int, default=3, help="re-launch a crashed run (it resumes) up to N times")
    args = ap.parse_args()
    import pandas as pd

    rows = []
    for name, kw in RUNS:
        if args.only and name not in args.only:
            continue
        s = summarize(name, kw, args.steps)
        if s and s["finished"]:
            print(f"[skip] {name} already finished: dev-sample CER {s['dev_sample_cer']}", flush=True)
        else:
            cmd = [sys.executable, "-u", os.path.join(HERE, "train_bilstm.py"), "--run", name,
                   "--max_steps", str(args.steps), "--eval_every", str(args.eval_every)]
            for k, v in kw.items():
                cmd += [f"--{k}", str(v)]
            env = dict(os.environ, PYTHONIOENCODING="utf-8")
            for attempt in range(1 + args.retries):
                print(f"[run] {name} (attempt {attempt + 1}): {' '.join(cmd[2:])}", flush=True)
                with open(os.path.join(ROOT, "results", "runs", f"{name}.out"), "a", encoding="utf-8") as out:
                    rc = subprocess.call(cmd, stdout=out, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
                if rc == 0:
                    break
                print(f"[fail] {name} exited with {rc}; see results/runs/{name}.out", flush=True)
                if attempt < args.retries:
                    print("  retrying in 60 s (resumes from models/{}/last.pt)".format(name), flush=True)
                    time.sleep(60)
            s = summarize(name, kw, args.steps)
        if s:
            rows.append(s)
            print(f"[done] {json.dumps(s)}", flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(ROOT, "results", "sweep_bilstm.csv"), index=False)
    print("sweep complete")


if __name__ == "__main__":
    main()
