#!/bin/bash
# Continue training a finished model on the FULL training data (warm restart: new warmup, then cosine decay),
# then compare it with the original on devlike.csv.
# Usage: bash continue.sh wide_v2 | wide_s2 | full_47M      (EPOCHS, LR, HOURS can be overridden)
# Defaults: BiLSTMs 2 epochs at lr 3e-4 (about 4 h), full_47M 1 epoch at lr 1.5e-4 (about 5 h). Stops after 7.5 h.
BASE=$1; RUN=cont_$BASE
[ -n "$BASE" ] || { echo "usage: continue.sh wide_v2|wide_s2|full_47M"; exit 1; }
source "$(dirname "$0")/setup.sh" 2 train_filtered
[ -f "models/$BASE/weights.pt" ] || { echo "STOP: models/$BASE/weights.pt is not in the repo"; exit 1; }
[ -s data/devlike.csv ] || python -u src/make_finetune_data.py --only_devlike || exit 1
case "$BASE" in
  full_*) LR=${LR:-1.5e-4}; EPOCHS=${EPOCHS:-1} ;;
  *)      LR=${LR:-3e-4};   EPOCHS=${EPOCHS:-2} ;;
esac
echo "continuing $BASE -> $RUN: $EPOCHS epoch(s), lr $LR"
torchrun --standalone --nproc_per_node=2 src/train_bilstm.py --run_name "$RUN" \
  --init_from "models/$BASE/weights.pt" --train_split train_filtered --epochs "$EPOCHS" --lr "$LR" \
  --warmup 1000 --min_lr_ratio 0.05 --max_hours "${HOURS:-7.5}" 2>&1 | tee "$RUN.out" | show "$RUN"
if [ "${PIPESTATUS[0]}" -ne 0 ]; then echo "FAILED:"; tail -30 "$RUN.out"; exit 1; fi
python src/export_weights.py "$RUN" --half
echo "== check on devlike.csv: clean dev articles, one line each, greedy. Lower is better =="
for r in "$BASE" "$RUN"; do
  echo "$r: $(python src/predict.py --input data/devlike.csv --output "devlike_$r.csv" --runs "$r" --beam 1 --score | tail -1)"
done
rm -rf data/processed/char_cache
echo "ALL DONE. Download models/$RUN/weights.pt and models/$RUN/args.json"
