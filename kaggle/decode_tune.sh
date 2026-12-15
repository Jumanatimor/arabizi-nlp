#!/bin/bash
# Try decoding settings for an ensemble on devlike.csv (clean dev articles, one line each, like test.csv).
# Usage: bash decode_tune.sh wide_v2 wide_s2 full_47M          No training. Lower CER is better.
source "$(dirname "$0")/setup.sh" 1
[ -s data/devlike.csv ] || python -u src/make_finetune_data.py --only_devlike || exit 1
for opt in "--beam 1" "--beam 3" "--beam 5" "--beam 3 --len_pen 0.6" "--beam 3 --len_pen 1.4" \
           "--beam 3 --seg_len 384" "--beam 3 --seg_len 256"; do
  res=$(python src/predict.py --input data/devlike.csv --output tune.csv --runs "$@" $opt --score | tail -1)
  echo "$opt: $res"
done
echo "ALL DONE"
