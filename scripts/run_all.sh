#!/usr/bin/env bash
# Train all nine experiments (3 models x 3 language pairs) sequentially.
#
#   bash scripts/run_all.sh                # full run, seed 13
#   bash scripts/run_all.sh --resume       # continue interrupted runs
#   bash scripts/run_all.sh --epochs 30    # override a setting
#
# Results: runs/<pair>/<model>_s13/{best.pt,test_metrics.json,predictions.tsv,...}
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p runs/_logs

PAIRS=("en-de" "en-fr" "en-cs")
MODELS=("transformer" "lstm_gru" "rnn_gru")
SEED="${SEED:-13}"

python -m mtlab.selftest

for pair in "${PAIRS[@]}"; do
  for model in "${MODELS[@]}"; do
    echo "=============================================================="
    echo ">>> $pair / $model / seed $SEED   ($(date '+%H:%M:%S'))"
    echo "=============================================================="
    python -m mtlab.train --pair "$pair" --model "$model" --seed "$SEED" "$@"
  done
done

echo "All runs finished. Building tables and figures..."
python -m mtlab.aggregate --root runs --out results
