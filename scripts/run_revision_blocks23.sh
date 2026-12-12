#!/usr/bin/env bash
# Revision blocks 2 and 3 (sequential, single GPU). Safe to re-run: finished runs are skipped.
#   Block 2a: patch-size-matched control, seeds 3-4, three backbones (6 runs)
#   Block 2b: patch-size-matched control on the 4 rotated splits, ResNet-50, seeds 0-1 (8 runs)
#   Block 3 : guided CutMix pasting the partner's lesion (guided_lesionpaste), 3 backbones x 5 seeds (15 runs)
set -euo pipefail
cd "$(dirname "$0")/.."
# Activate your environment first, or set VENV to its path.
if [ -n "${VENV:-}" ]; then source "$VENV/bin/activate"; fi
export NO_ALBUMENTATIONS_UPDATE=1
echo "=== [$(date '+%F %T')] Block 2a: patch_matched seeds 3-4 ==="
python -u scripts/run_phase4_ablation.py --stages t43s34
echo "=== [$(date '+%F %T')] Block 2b: patch_matched on rotated splits (ResNet-50) ==="
python -u scripts/run_phase3_multisplit.py --models resnet50 --augs cutout_cutmix_patch_matched --seeds 0 1 --skip-summary
echo "=== [$(date '+%F %T')] Block 3: guided_lesionpaste, 3 backbones x 5 seeds ==="
python -u scripts/run_phase4_ablation.py --stages lp
echo "=== [$(date '+%F %T')] ALL DONE ==="
