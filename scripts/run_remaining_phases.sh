#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
# Activate your environment first, or set VENV to its path.
if [ -n "${VENV:-}" ]; then source "$VENV/bin/activate"; fi
export NO_ALBUMENTATIONS_UPDATE=1

DRY_RUN=0
SKIP_PHASE6=0
SKIP_REPRO=0
APPLY_MANUSCRIPT=0
ONLY_STAGE=""
FROM_STAGE="t58"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --skip-phase6) SKIP_PHASE6=1; shift ;;
    --skip-repro) SKIP_REPRO=1; shift ;;
    --apply-manuscript) APPLY_MANUSCRIPT=1; shift ;;
    --only) ONLY_STAGE="$2"; shift 2 ;;
    --from) FROM_STAGE="$2"; shift 2 ;;
    -h|--help)
      cat <<EOF
Usage: bash scripts/run_remaining_phases.sh [OPTIONS]
  --dry-run           Show planned runs and completion status without training
  --skip-phase6       Skip optional Phase 6 (seeds 3-4 for EffNet & DeiT)
  --skip-repro        Skip T8.1 deterministic 1-seed re-training in Phase 8
  --apply-manuscript  Update article_conf/main.tex from main_v2.tex and compile PDF
  --only <stage>      Run only one stage: t58 | p4cal | p4abl | t33 | p6 | p7 | p8
  --from <stage>      Start from stage:   t58 | p4cal | p4abl | t33 | p6 | p7 | p8
EOF
      exit 0
      ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

STAGE_ORDER=(t58 p4cal p4abl t33 p6 p7 p8)

should_run() {
  local target="$1"
  if [[ -n "$ONLY_STAGE" ]]; then
    [[ "$target" == "$ONLY_STAGE" ]]
    return
  fi
  local reached=0
  for s in "${STAGE_ORDER[@]}"; do
    if [[ "$s" == "$FROM_STAGE" ]]; then
      reached=1
    fi
    if [[ "$s" == "$target" ]]; then
      [[ $reached -eq 1 ]]
      return
    fi
  done
  return 1
}

mkdir -p logs

if [[ $DRY_RUN -eq 1 ]]; then
  echo "=== [DRY RUN] Checking remaining phases status ==="
  echo "[t58]   Phase 5 finalization -> results_v2/tables/table_explainability.md & output/xai_diagnostics.md"
  echo "[p4cal] Phase 4 T4.1 (acceptance) + T4.7 (Temperature Scaling on 132 checkpoints)"
  python -u scripts/run_phase4_ablation.py --dry-run
  python -u scripts/run_phase3_multisplit.py --dry-run
  if [[ $SKIP_PHASE6 -eq 0 ]]; then
    python -u scripts/run_phase6_seeds.py --dry-run
  else
    echo "[p6]    Skipped (--skip-phase6)"
  fi
  echo "[p7]    Phase 7 framing, figures_v2, LaTeX tables, main_v2.tex"
  echo "[p8]    Phase 8 reproducibility & final_checklist.md"
  exit 0
fi

if should_run "t58"; then
  echo "=== [STAGE t58] Phase 5 Finalization (T5.8) ==="
  python -u scripts/run_phase5_finalize.py
fi

if should_run "p4cal"; then
  echo "=== [STAGE p4cal] Phase 4 Acceptance & Temperature Scaling (T4.1, T4.7) ==="
  python -u scripts/run_phase4_calibration.py --stages t41 t47
fi

if should_run "p4abl"; then
  echo "=== [STAGE p4abl] Phase 4 Guided Ablation & Controls (T4.2-T4.6, T4.8-T4.10) ==="
  python -u scripts/run_phase4_ablation.py
fi

if should_run "t33"; then
  echo "=== [STAGE t33] Phase 3 Multi-Split Replication (T3.3) ==="
  python -u scripts/run_phase3_multisplit.py
fi

if should_run "p6"; then
  if [[ $SKIP_PHASE6 -eq 0 ]]; then
    echo "=== [STAGE p6] Phase 6 Additional Seeds 3-4 & Reduced XAI (T6.1-T6.3) ==="
    python -u scripts/run_phase6_seeds.py
  else
    echo "=== [STAGE p6] Skipped (--skip-phase6) ==="
  fi
fi

if should_run "p7"; then
  echo "=== [STAGE p7] Phase 7 Figures, LaTeX Tables & Manuscript Sync (T7.1-T7.7) ==="
  if [[ $APPLY_MANUSCRIPT -eq 1 ]]; then
    python -u scripts/run_phase7_manuscript.py --apply-to-main --compile
  else
    python -u scripts/run_phase7_manuscript.py
  fi
fi

if should_run "p8"; then
  echo "=== [STAGE p8] Phase 8 Final Validation & Checklist (T8.1-T8.4) ==="
  if [[ $SKIP_REPRO -eq 1 ]]; then
    python -u scripts/run_phase8_validation.py
  else
    python -u scripts/run_phase8_validation.py --run-repro
  fi
fi

echo "=== REMAINING PHASES PIPELINE COMPLETE ==="
date
