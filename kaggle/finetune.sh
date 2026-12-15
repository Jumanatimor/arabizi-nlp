#!/bin/bash
# Short fine-tuning of a finished model on CLEAN lines (+ clean test_internal), then a check on devlike.csv.
# Usage: bash finetune.sh wide_v2 | wide_s2 | full_47M        (LR, EPOCHS, HOURS can be overridden)
# Needs the team dataset (newest version, with test_internal_norm.csv) under Input, GPU T4 x2, Internet on.
BASE=$1; RUN=ft_$BASE
[ -n "$BASE" ] || { echo "usage: finetune.sh wide_v2|wide_s2|full_47M"; exit 1; }
source "$(dirname "$0")/setup.sh" 2
for s in train_filtered test_internal; do
  [ -s "data/${s}_norm.csv" ] || { echo "STOP: ${s}_norm.csv not found. Add the newest team dataset under Input."; exit 1; }
done
[ -f "models/$BASE/weights.pt" ] || { echo "STOP: models/$BASE/weights.pt is not in the repo"; exit 1; }
[ -s data/ft_clean_norm.csv ] || python -u src/make_finetune_data.py || exit 1
python src/char_data.py --max_len 512 --split ft_clean | tail -3 || exit 1
case "$BASE" in full_*) LR=${LR:-5e-5} ;; *) LR=${LR:-1e-4} ;; esac
echo "fine-tuning $BASE -> $RUN, lr $LR"
torchrun --standalone --nproc_per_node=2 src/train_bilstm.py --run_name "$RUN" \
  --init_from "models/$BASE/weights.pt" --train_split ft_clean --epochs "${EPOCHS:-1}" --lr "$LR" \
  --warmup 300 --min_lr_ratio 0.1 --eval_every 2000 --max_hours "${HOURS:-10}" 2>&1 | tee "$RUN.out" | show "$RUN"
if [ "${PIPESTATUS[0]}" -ne 0 ]; then echo "FAILED:"; tail -30 "$RUN.out"; exit 1; fi
python src/export_weights.py "$RUN" --half
echo "== check on devlike.csv: clean dev articles, one line each, greedy. Lower is better =="
for r in "$BASE" "$RUN"; do
  echo "$r: $(python src/predict.py --input data/devlike.csv --output "devlike_$r.csv" --runs "$r" --beam 1 --score | tail -1)"
done
rm -rf data/processed/char_cache
echo "ALL DONE. Download models/$RUN/weights.pt and models/$RUN/args.json"
