#!/bin/bash
# Compare the trained models and every combination of them on 5,000 dev lines (beam 3).
# Add the notebooks' outputs (or a dataset holding the models) under Input first.
# Usage: bash ensemble.sh full_27M wide_v2 full_47M      FULL=1 also scores the best one on all of dev (hours)
source "$(dirname "$0")/setup.sh" 1
for r in "$@"; do
  f=$(find -L "$IN" -path "*/$r/best.pt" | head -1)
  [ -n "$f" ] || f=$(find -L "$IN" -path "*/$r/weights.pt" | head -1)
  [ -n "$f" ] || [ ! -f "models/$r/weights.pt" ] || { echo "$r <- repo"; continue; }
  [ -n "$f" ] || { echo "STOP: no best.pt for $r under Input. Found:"; find -L "$IN" -name "*.pt"; exit 1; }
  mkdir -p "models/$r"; ln -sf "$f" "models/$r/"
  echo "$r <- $f"
done
python -u src/ensemble.py --runs "$@" --lines "${LINES_N:-5000}" --beam 3 ${FULL:+--full} 2>&1 | tee ensemble.out
[ "${PIPESTATUS[0]}" -eq 0 ] && echo "ALL DONE" || echo "FAILED"
