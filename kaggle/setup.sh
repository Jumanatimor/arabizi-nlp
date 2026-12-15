# Sourced by the other scripts: packages, data links, GPU check, train cache.
# Usage: source setup.sh <number of GPUs needed> <train split> [<train split> ...]
set -o pipefail
NEED=$1; shift
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
IN=${KAGGLE_IN:-/kaggle/input}
pip install -q rapidfuzz
for f in $(find -L "$IN" -name "*_norm.csv"); do ln -sf "$f" data/; done
for s in "$@" dev; do
  [ -s "data/${s}_norm.csv" ] || { echo "STOP: ${s}_norm.csv not found. Add the team dataset under Input."; exit 1; }
done
GPUS=$(python -c "import torch; print(torch.cuda.device_count())")
echo "GPUs found: $GPUS"
[ "$GPUS" -ge "$NEED" ] || { echo "STOP: $NEED GPUs needed. Set Accelerator to GPU T4 x2."; exit 1; }
for s in "$@"; do
  [ -f "data/processed/char_cache/${s}_L512/meta.json" ] && continue
  echo "converting $s to numbers (a few minutes)..."
  python src/char_data.py --max_len 512 --split "$s" | tail -3 || exit 1
done

SHOW="initialised|parameters|planned|resumed|dev \(|rror|finished"
show() { grep --line-buffered -E "$SHOW" | sed -u "s/^/[$1] /"; }

# Continue a run from an earlier session: add that notebook's output under Input.
restore() {
  local last
  last=$(find -L "$IN" -path "*/models/$1/last.pt" | head -1)
  [ -n "$last" ] && [ ! -f "models/$1/last.pt" ] || return 0
  mkdir -p "models/$1" "results/runs/$1"
  cp "$(dirname "$last")"/* "models/$1/"
  cp "$(dirname "$last")/../../results/runs/$1"/* "results/runs/$1/" 2>/dev/null
  echo "restored $1 from $last"
}
