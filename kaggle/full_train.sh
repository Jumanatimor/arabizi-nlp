#!/bin/bash
# Full training of one model on both GPUs (stops cleanly after 10 h; start it again to continue).
# Usage: bash full_train.sh wide | wide2 | 27M | 47M  [train | train_filtered]
# wide2 = wide with another random seed, as an extra ensemble member
MODEL=$1; SPLIT=${2:-train_filtered}
T="--arch transformer --dropout 0.1 --lr 0.0005 --warmup 4000 --enc_layers 6 --dec_layers 6"
case "$MODEL" in
  wide) RUN=wide_v2;  A="--emb 256 --enc_hidden 384 --dec_hidden 768 --dropout 0.1" ;;
  wide2) RUN=wide_s2; A="--emb 256 --enc_hidden 384 --dec_hidden 768 --dropout 0.1 --seed 43" ;;
  27M)  RUN=full_27M; A="$T --d_model 384 --heads 6 --ff 1536" ;;
  47M)  RUN=full_47M; A="$T --d_model 512 --heads 8 --ff 2048" ;;
  *) echo "usage: full_train.sh wide|wide2|27M|47M [train|train_filtered]"; exit 1 ;;
esac
source "$(dirname "$0")/setup.sh" 2 "$SPLIT"
restore "$RUN"
torchrun --standalone --nproc_per_node=2 src/train_bilstm.py --run_name "$RUN" \
  --train_split "$SPLIT" $A --epochs 3 --max_hours "${HOURS:-10}" 2>&1 | tee "$RUN.out" | show "$RUN"
if [ "${PIPESTATUS[0]}" -ne 0 ]; then echo "FAILED:"; tail -30 "$RUN.out"; exit 1; fi
python -u src/train_bilstm.py --run "$RUN" --eval_full 2>&1 | tail -15
rm -rf data/processed/char_cache
echo "ALL DONE. Keep models/$RUN/best.pt and last.pt"
