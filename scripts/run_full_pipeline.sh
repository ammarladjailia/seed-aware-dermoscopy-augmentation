#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
# Activate your environment first, or set VENV to its path.
if [ -n "${VENV:-}" ]; then source "$VENV/bin/activate"; fi
export NO_ALBUMENTATIONS_UPDATE=1

echo "=== [STAGE 1] Waiting / Running Milestone 2 Baseline ==="
if [ ! -f runs/resnet50__none__seed0/metrics.json ]; then
  python -u scripts/train.py --model resnet50 --aug none --seed 0
fi
if [ ! -f runs/resnet50__classic__seed0/metrics.json ]; then
  python -u scripts/train.py --model resnet50 --aug classic --seed 0
fi
if [ ! -f runs/resnet50__classic__wloss__seed0/metrics.json ] && [ ! -f results/hparam_search.csv ]; then
  python -u scripts/train.py --model resnet50 --aug classic --seed 0 --imbalance weighted_loss --run-suffix __wloss
fi

echo "=== [STAGE 2] Selecting Imbalance Strategy on Validation ==="
if [ ! -f results/hparam_search.csv ]; then
  python -u scripts/select_imbalance.py
fi

echo "=== [STAGE 3] Milestone 5: ResNet-50 Full Ablation (12 augs x 5 seeds = 60 runs) ==="
python -u scripts/run_all.py --models resnet50 --augs all --seeds 0 1 2 3 4

echo "=== [STAGE 4] Evaluating ResNet-50 Runs on Test + ISIC 2019 ==="
for run_dir in runs/resnet50__*__seed*; do
  [ -f "$run_dir/best.pt" ] || continue
  has_eval=$(python -c "import json; d=json.load(open('$run_dir/metrics.json')); print('yes' if ('test' in d and 'isic2019' in d) else 'no')")
  if [ "$has_eval" = "no" ]; then
    python -u scripts/evaluate.py --run "$run_dir" --split test --external isic2019
  fi
done

echo "=== [STAGE 5] Milestone 6: Explainability on ResNet-50 (seeds 0, 1, 2) ==="
for run_dir in runs/resnet50__*__seed0 runs/resnet50__*__seed1 runs/resnet50__*__seed2; do
  [ -f "$run_dir/best.pt" ] || continue
  if [ ! -f "$run_dir/explain_summary.json" ]; then
    python -u scripts/explain.py --run "$run_dir" --methods gradcampp,scorecam
  fi
done

echo "=== [STAGE 6] Milestone 8: Secondary Models (efficientnet_b0, deit_small, seeds 0 1 2) ==="
python -u scripts/run_all.py --models efficientnet_b0 deit_small --augs all --seeds 0 1 2

for run_dir in runs/efficientnet_b0__*__seed* runs/deit_small__*__seed*; do
  [ -f "$run_dir/best.pt" ] || continue
  has_eval=$(python -c "import json; d=json.load(open('$run_dir/metrics.json')); print('yes' if ('test' in d and 'isic2019' in d) else 'no')")
  if [ "$has_eval" = "no" ]; then
    python -u scripts/evaluate.py --run "$run_dir" --split test --external isic2019
  fi
  if [ ! -f "$run_dir/explain_summary.json" ]; then
    python -u scripts/explain.py --run "$run_dir"
  fi
done

echo "=== [STAGE 7] Milestone 7: Statistics, Tables, and Figures ==="
python -u scripts/make_figures.py
echo "=== FULL PIPELINE COMPLETE ==="
date
