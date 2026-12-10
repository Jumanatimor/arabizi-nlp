"""Append experiment results to results/leaderboard.csv and save dev predictions.

    from leaderboard import log_result
    log_result("B1_dict", "word dict + B0 fallback, cfg=configs/normalize.json",
               scores, ids, preds, refs, notes="...")

Leaderboard columns: timestamp, system_name, config, cer, wer, em, n_dev, notes
Predictions go to results/predictions/<system_name>.csv (ID, prediction, reference),
UTF-8 with BOM so Excel shows Arabic correctly.
"""
from __future__ import annotations

import csv
import datetime as _dt
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEADERBOARD = os.path.join(ROOT, "results", "leaderboard.csv")
PRED_DIR = os.path.join(ROOT, "results", "predictions")
FIELDS = ["timestamp", "system_name", "config", "cer", "wer", "em", "n_dev", "notes"]


def save_predictions(system_name: str, ids, preds, refs=None) -> str:
    os.makedirs(PRED_DIR, exist_ok=True)
    path = os.path.join(PRED_DIR, f"{system_name}.csv")
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh, quoting=csv.QUOTE_ALL)
        w.writerow(["ID", "prediction"] + (["reference"] if refs is not None else []))
        for i, row in enumerate(zip(ids, preds)):
            w.writerow(list(row) + ([refs[i]] if refs is not None else []))
    return path


def log_result(system_name: str, config: str, scores: dict, ids=None, preds=None, refs=None,
               notes: str = "") -> None:
    """Append one row to the leaderboard (creating it with a header if needed)."""
    os.makedirs(os.path.dirname(LEADERBOARD), exist_ok=True)
    new = not os.path.exists(LEADERBOARD)
    with open(LEADERBOARD, "a", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({
            "timestamp": _dt.datetime.now().isoformat(timespec="seconds"),
            "system_name": system_name, "config": config,
            "cer": f"{scores['cer']:.5f}", "wer": f"{scores['wer']:.5f}", "em": f"{scores['em']:.3f}",
            "n_dev": scores.get("n", ""), "notes": notes,
        })
    if preds is not None:
        save_predictions(system_name, ids if ids is not None else range(len(preds)), preds, refs)
