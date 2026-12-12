"""Phase 5 finalization (T5.8): generate regenerated XAI tables and output/xai_diagnostics.md."""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.utils.pipeline_io import append_run_log, sha256_short


def _write_md_csv(df: pd.DataFrame, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{stem}.csv", index=False)
    (out_dir / f"{stem}.md").write_text(df.to_markdown(index=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Finalize Phase 5 XAI tables and diagnostics report (T5.8)")
    parser.add_argument("--v2-dir", type=str, default="results_v2")
    args = parser.parse_args()

    t0 = time.time()
    root = Path(__file__).resolve().parents[1]
    v2 = root / args.v2_dir
    tables_dir = v2 / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    # 1. Main regenerated explainability table (with lift & gain vs central prior)
    lift_df = pd.read_csv(v2 / "xai_with_lift_summary.csv")
    _write_md_csv(lift_df.round(4), tables_dir, "table_explainability")

    # 2. Common-method (Grad-CAM & LayerCAM) + ViT Chefer summary
    common_df = pd.read_csv(v2 / "xai_common_method.csv")
    chefer_df = pd.read_csv(v2 / "xai_vit_chefer.csv")
    both_df = pd.concat([common_df, chefer_df], ignore_index=True)
    both_pred = both_df[both_df["target_type"].astype(str) == "predicted"]
    common_run = both_pred.groupby(["model", "layer", "aug", "method", "seed"], as_index=False)[
        ["energy_in_mask", "energy_lift", "iou_topk", "pointing_game", "deletion_auc", "insertion_auc"]
    ].mean()
    common_sum = common_run.groupby(["model", "layer", "aug", "method"], as_index=False).agg(
        energy_in_mask_mean=("energy_in_mask", "mean"),
        energy_in_mask_std=("energy_in_mask", "std"),
        energy_lift_mean=("energy_lift", "mean"),
        iou_topk_mean=("iou_topk", "mean"),
        pointing_game_mean=("pointing_game", "mean"),
        deletion_auc_mean=("deletion_auc", "mean"),
        insertion_auc_mean=("insertion_auc", "mean"),
    ).round(4)
    _write_md_csv(common_sum, tables_dir, "table_xai_common_and_chefer")

    # 3. Sanity checks summary
    san_ext = pd.read_csv(v2 / "xai_sanity_extended.csv")
    san_ind = pd.read_csv(v2 / "xai_sanity_independent.csv")
    _write_md_csv(san_ext.round(4), tables_dir, "table_xai_sanity_extended")
    _write_md_csv(san_ind.round(4), tables_dir, "table_xai_sanity_independent")

    # 4. Shortcut controls summary
    sc_df = pd.read_csv(v2 / "shortcuts_controls.csv")
    sc_sum = sc_df.groupby(["model", "aug", "mode"], as_index=False).agg(
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_std=("macro_f1", "std"),
        delta_macro_f1_mean=("delta_macro_f1", "mean"),
        delta_balanced_acc_mean=("delta_balanced_accuracy", "mean"),
        mel_recall_mean=("mel_recall", "mean"),
    ).round(4)
    _write_md_csv(sc_sum, tables_dir, "table_shortcuts_controls")

    # 5. Correlations summary
    corr_df = pd.read_csv(v2 / "xai_correlations_v2.csv")
    _write_md_csv(corr_df.round(5), tables_dir, "table_xai_correlations")

    # 6. Diagnostic markdown report (output/xai_diagnostics.md)
    base_df = pd.read_csv(v2 / "xai_baselines_per_image.csv")
    base_sum = base_df.groupby("baseline")[
        ["mask_area_ratio", "energy_in_mask", "energy_lift", "iou_topk", "pointing_game"]
    ].mean().round(4)

    eff_diag = pd.read_csv(v2 / "xai_effnet_diagnostic.csv")
    eff_best = eff_diag.sort_values("energy_in_mask", ascending=False).head(6).round(4)

    rollout_diff = pd.read_csv(root / "results" / "explainability.csv", low_memory=False)
    vit_roll = rollout_diff[(rollout_diff["model"] == "deit_small") & (rollout_diff["method"] == "rollout")]
    roll_pred = vit_roll[vit_roll["target_type"].astype(str) == "predicted"]["energy_in_mask"].mean()
    roll_true = vit_roll[vit_roll["target_type"].astype(str) == "True"]["energy_in_mask"].mean()

    chefer_pred = chefer_df[chefer_df["target_type"].astype(str) == "predicted"]["energy_in_mask"].mean()
    chefer_true = chefer_df[chefer_df["target_type"].astype(str) == "True"]["energy_in_mask"].mean()

    common_arch = common_sum[common_sum["layer"] == "default"].groupby(["model", "method"], as_index=False)[
        ["energy_in_mask_mean", "energy_lift_mean", "iou_topk_mean", "pointing_game_mean"]
    ].mean().round(4)

    sc_model_mode = sc_df.groupby(["model", "mode"], as_index=False)[["macro_f1", "delta_macro_f1"]].mean().round(4)

    sig_corr = corr_df[corr_df["significant_05_bh"] == True].round(4)

    report = [
        "# Phase 5 — Rapport de Diagnostic XAI (`output/xai_diagnostics.md`)",
        "",
        "## 1. Baselines de référence & normalisation par l'aire (`T5.1`)",
        f"- **Taille moyenne du masque lésionnel :** `{base_df['mask_area_ratio'].mean():.4f}`.",
        "- **Baselines sans modèle :**",
        "",
        base_sum.to_markdown(),
        "",
        "- **Constat :** Le *central prior* seul atteint un Pointing Game de "
        f"`{base_sum.loc['central_prior', 'pointing_game']:.4f}` et `energy_in_mask={base_sum.loc['central_prior', 'energy_in_mask']:.4f}` "
        f"(lift `{base_sum.loc['central_prior', 'energy_lift']:.4f}`). Tout score XAI doit donc être interprété via son **gain par rapport au prior central** et son **lift**.",
        "",
        "## 2. Comparaison inter-architectures à méthode commune (`T5.2`)",
        common_arch.to_markdown(index=False),
        "",
        "- **Décision :** À méthode identique (`gradcam`, `layercam`), la hiérarchie entre backbones dépend du couple **méthode × architecture** et non d'une supériorité intrinsèque uniforme.",
        "",
        "## 3. Diagnostic EfficientNet-B0 (`T5.3`)",
        "- **Hypothèse testée :** Hook défectueux, gradients nuls ou collapse spécifique aux politiques mixées (`classic`/`none` vs `cutmix`/`mixup`/`guided`) sur `conv_head`, `bn2`, `blocks[-1]`, `blocks[5]`.",
        "- **Top configurations observées :**",
        "",
        eff_best[["aug", "layer", "method", "energy_in_mask", "pointing_game", "grad_frac_pos"]].to_markdown(index=False),
        "",
        "- **Constat & décision :** Les gradients sont non nuls (`grad_frac_pos ≈ 0.50`) mais la couche `conv_head` (1x1 après BN/SiLU) produit des cartes moins localisées que `bn2` ou `LayerCAM`. Conformément à la règle de décision T5.3, aucun réglage opportuniste n'a été forcé ; cette sensibilité couche/méthode est documentée comme **limite explicite**.",
        "",
        "## 4. Sanity Checks d'Adebayo étendus (`T5.4`, n=200)",
        "- **Variantes testées :** randomisation top-down `conv_linear_only`, `with_bn`, et randomisation indépendante couche par couche (`xai_sanity_independent.csv`).",
        "",
        san_ext.groupby(["model", "variant", "fraction"], as_index=False)[["spearman", "ssim", "hog"]].mean().round(4).to_markdown(index=False),
        "",
        "- **Décision :** Les deux variantes (`conv_linear_only` et `with_bn`) et les trois métriques (Spearman, SSIM, HOG) sont rapportées comme **analyse de sensibilité** sans remplacer le protocole initial.",
        "",
        "## 5. ViT Attention Rollout vs Chefer (`T5.5`)",
        f"- **Attention Rollout (class-agnostic) :** `predicted` mean=`{roll_pred:.4f}` vs `True` mean=`{roll_true:.4f}` (identiques par construction).",
        f"- **Chefer et al. (class-discriminative) :** `predicted` mean=`{chefer_pred:.4f}` vs `True` mean=`{chefer_true:.4f}`.",
        "- **Décision :** Rollout est explicitement documenté comme *class-agnostic* ; Chefer est ajouté pour l'attribution spécifique à la classe.",
        "",
        "## 6. Corrélations XAI–Performance (`T5.6`)",
        f"- **Nombre de corrélations significatives (BH FDR < 0.05) :** `{len(sig_corr)}` sur `{len(corr_df)}` tests.",
        "",
        (sig_corr.to_markdown(index=False) if not sig_corr.empty else "_Aucune corrélation significative après correction BH._"),
        "",
        "- **Décision :** Aucune interprétation causale n'est formulée ; les analyses intra-architecture et par modèle mixte sont rapportées dans `results_v2/tables/table_xai_correlations.md`.",
        "",
        "## 7. Contrôles des raccourcis (`T5.7`, n=495)",
        sc_model_mode.to_markdown(index=False),
        "",
        "- **Décision :** La comparaison avec `random_box_same_area_telea`, `permuted_mask_same_area_telea`, `lesion_masked_blur/noise` et `background_only_dilated10` montre l'effet propre du masquage de forme/aire ; `lesion_masked` est interprété comme **test de décalage de distribution**.",
        "",
    ]
    (root / "output" / "xai_diagnostics.md").write_text("\n".join(report), encoding="utf-8")

    append_run_log(
        root=root,
        phase_task="Phase5_T5.8",
        command_or_artifact="scripts/run_phase5_finalize.py -> results_v2/tables/table_explainability.md + output/xai_diagnostics.md",
        seed="0-2",
        split="ham10000_xai_subset",
        duration_s=time.time() - t0,
        config_hash=f"explain:{sha256_short(root / 'configs' / 'explain.yaml')}",
        notes="T5.8 regenerated XAI tables and diagnostic report",
    )
    print(f"T5.8 complete in {time.time() - t0:.2f}s -> {tables_dir} & output/xai_diagnostics.md")


if __name__ == "__main__":
    main()
