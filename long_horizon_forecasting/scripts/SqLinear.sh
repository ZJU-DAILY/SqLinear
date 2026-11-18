#!/usr/bin/env bash
set -euo pipefail

SCENARIO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${SCENARIO_DIR}"

datasets=(SD GBA GLA CA)
horizons=(48 96 192 672)

for dataset in "${datasets[@]}"; do
  for horizon in "${horizons[@]}"; do
    python experiments/train_seed.py \
      -c "baselines/SqLinear/${dataset}_96_${horizon}.py" \
      -g "${GPU_ID:-0}"
  done
done
