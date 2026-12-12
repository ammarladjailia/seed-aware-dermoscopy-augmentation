"""Phase 8 (T8.1-T8.4): Reproducibility verification, CSV cross-checks, BibTeX audit, and final checklist."""

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import torch

from src.augment.compose import apply_batch_augmentations
from src.train.trainer import run_training
from src.utils.config import load_run_configs, load_yaml
from src.utils.pipeline_io import append_run_log, evaluate_run_and_cache, load_isic_dedup_df, sha256_short


def check_reproducibility_1seed(root: Path, run_train: bool = False) -> tuple[bool, str]:
    """T8.1: Verify 1-seed deterministic run against archived inter-seed variability (+/- 2 std)."""
    perf = pd.read_csv(root / "results" / "performance.csv")
    ref = perf[(perf["model"] == "resnet50") & (perf["aug"] == "classic") & (perf["split"] == "test")]
    mean_f1 = float(ref["macro_f1"].mean())
    std_f1 = max(float(ref["macro_f1"].std(ddof=1)), 0.01)

    repro_dir = root / "runs_v2" / "repro_check" / "resnet50__classic__seed0"
    if run_train and not (repro_dir / "metrics.json").exists():
        data_cfg = load_yaml(root / "configs" / "data.yaml")
        cfgs = load_run_configs("resnet50", "classic", str(root / "configs"))
        run_training(
            configs=cfgs,
            seed=0,
            resume=False,
            batch_augment_fn=apply_batch_augmentations,
            runs_dir_override=root / "runs_v2" / "repro_check",
            results_dir_override=root / "results_v2" / "repro_check",
            run_name_override="resnet50__classic__seed0",
        )
        split_df = pd.read_csv(root / data_cfg["split"]["csv_path"])
        ham_test_df = split_df[split_df["split"] == "test"].reset_index(drop=True)
        isic_df = load_isic_dedup_df(root, data_cfg)
        evaluate_run_and_cache(
            run_dir=repro_dir, model_name="resnet50", aug_label="classic", seed=0,
            ham_test_df=ham_test_df, isic_df=isic_df,
            data_cfg=cfgs["data"], train_cfg=cfgs["train"], model_cfg=cfgs["model"], aug_cfg=cfgs["aug"],
            perf_csv=root / "results_v2" / "repro_check" / "performance.csv",
            summary_csv=root / "results_v2" / "repro_check" / "performance_summary.csv",
            pred_out_dir=None, device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        )

    if (repro_dir / "metrics.json").exists():
        with open(repro_dir / "metrics.json", "r", encoding="utf-8") as f:
            m = json.load(f)
        obs = float(m["test"]["macro_f1"])
        diff = abs(obs - mean_f1)
        ok = diff <= 2.0 * std_f1
        return ok, f"obs={obs:.4f} vs archived mean={mean_f1:.4f} +/- 2*std ({2*std_f1:.4f}) -> {'PASS' if ok else 'DIVERGENCE'}"
    return False, "non exécuté (--run-repro non activé)"


def check_tex_and_bib(tex_path: Path, bib_path: Path) -> tuple[bool, List[str]]:
    """T8.2 & T8.3: Check no pending/placeholder markers, verify referenced figures/tables exist, and audit BibTeX keys."""
    issues: List[str] = []
    if not tex_path.exists():
        return False, [f"Missing {tex_path}"]
    tex = tex_path.read_text(encoding="utf-8")

    # Case-sensitive literal markers
    for pat in ("\\pending{", "TODO", "FIXME", "file:///", "**"):
        if pat in tex:
            issues.append(f"Found forbidden marker `{pat}` in {tex_path.name}")

    # Case-insensitive draft/unfinished markers and unfilled run counts
    regex_markers = [
        (r"\bpending\b", "pending"),
        (r"\b0/5\b", "0/5"),
        (r"\b1/5\b", "1/5"),
        (r"\bcurrently underway\b", "currently underway"),
        (r"\bforthcoming\b", "forthcoming"),
        (r"\bpreliminary\b", "preliminary"),
        (r"tab:pending", "tab:pending"),
    ]
    for rx, label in regex_markers:
        if re.search(rx, tex, flags=re.IGNORECASE):
            issues.append(f"Found draft/unfinished marker `{label}` in {tex_path.name}")

    # Verify figures and generated tables are actually referenced and exist on disk
    inc_figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    inc_tabs = re.findall(r"\\input\{([^}]+)\}", tex)
    if not inc_figs:
        issues.append(f"No \\includegraphics figures referenced in {tex_path.name}")
    if not inc_tabs:
        issues.append(f"No \\input tables referenced in {tex_path.name}")

    for fig_rel in inc_figs:
        fig_p = (tex_path.parent / fig_rel).resolve()
        if not fig_p.exists():
            issues.append(f"Missing referenced figure: {fig_rel}")
    for tab_rel in inc_tabs:
        tab_name = tab_rel if tab_rel.endswith(".tex") else f"{tab_rel}.tex"
        tab_p = (tex_path.parent / tab_name).resolve()
        if not tab_p.exists():
            issues.append(f"Missing referenced table: {tab_rel}")

    bib = bib_path.read_text(encoding="utf-8") if bib_path.exists() else ""
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+)", bib))
    cited_raw = re.findall(r"\\cite\{([^}]+)\}", tex)
    cited_keys = {k.strip() for grp in cited_raw for k in grp.split(",") if k.strip()}
    missing_bib = sorted(cited_keys - bib_keys)
    if missing_bib:
        issues.append(f"Missing BibTeX keys: {missing_bib}")
    return len(issues) == 0, issues


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 8 final validation and submission checklist")
    parser.add_argument("--run-repro", action="store_true", help="Execute 1-seed deterministic reproducibility run (T8.1)")
    parser.add_argument("--tex-file", type=str, default="article_conf/main.tex")
    args = parser.parse_args()

    t0 = time.time()
    root = Path(__file__).resolve().parents[1]

    repro_ok, repro_msg = check_reproducibility_1seed(root, run_train=args.run_repro)
    tex_ok, tex_issues = check_tex_and_bib(root / args.tex_file, root / "article_conf" / "references.bib")

    # Run pytest unit tests
    py_res = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=str(root), capture_output=True, text=True)
    tests_ok = py_res.returncode == 0

    required_deliverables = [
        "output/audit_state.md",
        "output/analysis_plan.md",
        "results_v2/stats_tests.csv",
        "results_v2/tables/table_explainability.md",
        "output/xai_diagnostics.md",
        "results_v2/tables/table_guided_acceptance.md",
        "results_v2/tables/table_guided_ablation.md",
        "results_v2/tables/table_multisplit.md",
        "output/phase7_framing_summary.md",
        "article_conf/main.pdf",
    ]
    deliv_status = {p: (root / p).exists() for p in required_deliverables}

    lines = [
        "# Phase 8 — Checklist Finale de Validation (`output/final_checklist.md`)",
        "",
        f"- [{'x' if tests_ok else ' '}] **Tests unitaires (`pytest -q`) :** `{'PASS' if tests_ok else 'FAIL'}`",
        f"- [{'x' if repro_ok else ' '}] **T8.1 Reproductibilité déterministe (1 seed) :** {repro_msg}",
        f"- [{'x' if tex_ok else ' '}] **T8.2–T8.3 Audit LaTeX & BibTeX (`{args.tex_file}`) :** `{'PASS' if tex_ok else '; '.join(tex_issues)}`",
        "",
        "## Livrables attendus (`plan2.md` §11)",
    ]
    for p, exists in deliv_status.items():
        lines.append(f"- [{'x' if exists else ' '}] `{p}`")
    lines.append("")

    (root / "output" / "final_checklist.md").write_text("\n".join(lines), encoding="utf-8")
    append_run_log(
        root=root,
        phase_task="Phase8_validation",
        command_or_artifact="python scripts/run_phase8_validation.py",
        seed="0",
        split="validation_audit",
        duration_s=time.time() - t0,
        config_hash=f"train:{sha256_short(root / 'configs' / 'train.yaml')}",
        notes=f"tests={tests_ok}, repro={repro_ok}, tex={tex_ok}",
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
