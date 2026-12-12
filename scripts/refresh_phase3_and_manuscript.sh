#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
# Activate your environment first, or set VENV to its path.
if [ -n "${VENV:-}" ]; then source "$VENV/bin/activate"; fi
export NO_ALBUMENTATIONS_UPDATE=1

mkdir -p logs

{
  echo "[$(date -Is)] Starting post-Phase6 Phase 3 stats refresh (mel_recall CI fix)..."
  python -u scripts/run_phase3_stats.py --n-boot 2000

  echo "[$(date -Is)] Re-running Phase 7 manuscript sync & LaTeX compilation..."
  python -u scripts/run_phase7_manuscript.py --apply-to-main --compile

  echo "[$(date -Is)] Re-running Phase 8 final validation & checklist..."
  python -u scripts/run_phase8_validation.py --run-repro

  echo "[$(date -Is)] Refresh complete."
} 2>&1 | tee -a logs/refresh_phase3_and_manuscript.log
