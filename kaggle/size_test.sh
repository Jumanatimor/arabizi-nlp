#!/bin/bash
# Transformer size test: 27M on GPU 0, 47M on GPU 1, 20,000 steps each, then the full dev score.
source "$(dirname "$0")/setup.sh" 2 train_filtered
C="--arch transformer --train_split train_filtered --dropout 0.1"
C="$C --lr 0.0005 --warmup 4000 --max_steps ${STEPS:-20000}"
one() {
  export CUDA_VISIBLE_DEVICES=$1
  local name=$2; shift 2
  python -u src/train_bilstm.py --run "$name" $C "$@" 2>&1 | tee "$name.out" | show "$name"
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then echo "[$name] FAILED:"; tail -15 "$name.out"; return 1; fi
  python -u src/train_bilstm.py --run "$name" --eval_full 2>&1 | tee "$name.eval.out" | tail -15 | sed "s/^/[$name] /"
}
one 0 t_27M --d_model 384 --heads 6 --enc_layers 6 --dec_layers 6 --ff 1536 &
A=$!
one 1 t_47M --d_model 512 --heads 8 --enc_layers 6 --dec_layers 6 --ff 2048 &
B=$!
wait $A; RA=$?; wait $B; RB=$?
rm -rf data/processed/char_cache
[ $RA -eq 0 ] && [ $RB -eq 0 ] && echo "ALL DONE"
