#!/bin/bash
# Ensemble options on devlike.csv: weights, geometric averaging, MBR. Usage: bash decode_tune2.sh wide_v2 wide_s2 full_47M
# Weights are given in the order of the runs (the last run is full_47M in the usage above).
source "$(dirname "$0")/setup.sh" 1
[ -s data/devlike.csv ] || python -u src/make_finetune_data.py --only_devlike || exit 1
for opt in "--beam 3 --mbr" "--beam 3 --avg geometric" "--beam 3 --weights 1 1 2" "--beam 3 --weights 2 2 1" \
           "--beam 5 --mbr"; do
  res=$(python src/predict.py --input data/devlike.csv --output tune.csv --runs "$@" $opt --score | tail -1)
  echo "$opt: $res"
done
echo "ALL DONE"
