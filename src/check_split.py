"""Check that your split and generated data files are identical to the team's reference.

The reference fingerprints (file size + MD5 of the bytes) are committed in data/splits/fingerprints.json.
All files are written by our own scripts with csv.writer, so identical inputs and code give identical bytes.

Usage:
    python src/check_split.py            # compare your files with the committed fingerprints
    python src/check_split.py --write    # (reference machine only) record fingerprints after a rebuild

Exit code 0 = everything that exists matches; 1 = at least one mismatch.
"""
import argparse
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = os.path.join(ROOT, "data", "splits", "fingerprints.json")
FILES = [
    # the raw input (not in git): if this differs, everything downstream will
    "data/dataset.csv",
    # the split itself (committed, must match)
    "data/splits/train_ids.txt", "data/splits/dev_ids.txt", "data/splits/test_internal_ids.txt",
    # generated line files (not in git; must match if you rebuilt them)
    "data/train.csv", "data/dev.csv", "data/test_internal.csv",
    "data/dev_articles.csv", "data/test_internal_articles.csv",
    "data/train_norm.csv", "data/dev_norm.csv", "data/test_internal_norm.csv",
    "data/train_filtered_norm.csv",
    "data/vocab_src.json", "data/vocab_tgt.json",
]


def fingerprint(path, block=1 << 24):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(block)
            if not b:
                break
            h.update(b)
    return {"bytes": os.path.getsize(path), "md5": h.hexdigest()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    if args.write:
        out = {}
        for rel in FILES:
            p = os.path.join(ROOT, rel)
            if os.path.exists(p):
                out[rel] = fingerprint(p)
                print(f"{rel}: {out[rel]['md5']}")
        with open(REF, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
        print(f"wrote {REF}")
        return
    with open(REF, encoding="utf-8") as fh:
        ref = json.load(fh)
    bad = 0
    for rel, want in ref.items():
        p = os.path.join(ROOT, rel)
        if not os.path.exists(p):
            print(f"[missing] {rel}")
            continue
        got = fingerprint(p)
        ok = got == want
        bad += not ok
        print(f"[{'ok' if ok else 'MISMATCH'}] {rel}" + ("" if ok else f"  yours {got}  team {want}"))
    if bad:
        print(f"\n{bad} file(s) differ. Check that dataset.csv and the code match the team's commit, then re-run "
              "build_clean.py, split.py and finalize_preprocessing.py.")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
