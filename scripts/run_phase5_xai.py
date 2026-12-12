"""Phase 5 (T5.1-T5.8): XAI baselines, common-method checks, EffNet diagnostic, sanity, ViT Chefer, correlations, shortcut controls."""

import argparse
import csv
import hashlib
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests

from src.data.dataset import HAM10000Dataset
from src.data.preprocessing import build_transforms
from src.eval.metrics import compute_classification_metrics
from src.explain.alignment import compute_alignment_metrics
from src.explain.attribution import generate_attribution_maps, normalize_saliency_map, resolve_module_path
from src.explain.baselines import (
    compute_energy_lift,
    fit_central_prior_sigmas,
    make_central_prior_map,
    make_random_smoothed_map,
    make_sobel_edge_map,
)
from src.explain.fidelity import compute_deletion_insertion
from src.explain.sanity import run_cascading_sanity_check, run_independent_sanity_check
from src.explain.shortcuts import apply_shortcut_intervention, make_bg_disjoint_same_area_mask, make_random_same_area_mask
from src.models.factory import build_model, load_checkpoint_weights
from src.utils.config import load_run_configs, load_yaml


def _stratified_subset(df: pd.DataFrame, subset_size: int, seed: int) -> pd.DataFrame:
    if subset_size <= 0 or subset_size >= len(df):
        return df.reset_index(drop=True)
    parts = []
    for _, grp in df.groupby("dx"):
        n = max(1, int(round(subset_size * len(grp) / len(df))))
        n = min(n, len(grp))
        parts.append(grp.sample(n=n, random_state=seed))
    return pd.concat(parts, ignore_index=True).head(subset_size)


def _tensor_to_uint8(img: torch.Tensor, mean: List[float], std: List[float]) -> np.ndarray:
    t = img.clone().cpu()
    for c in range(3):
        t[c] = t[c] * std[c] + mean[c]
    return (t.clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)


def _load_xai_subset(root: Path, data_cfg: Dict[str, Any], aug_cfg: Dict[str, Any], subset_size: int = 500):
    split_df = pd.read_csv(root / data_cfg["split"]["csv_path"])
    test_df = split_df[split_df["split"] == "test"].reset_index(drop=True)
    sub_df = _stratified_subset(test_df, subset_size, seed=0)
    eval_tf = build_transforms(aug_cfg, data_cfg, is_train=False)
    ds = HAM10000Dataset(sub_df, data_cfg, transform=eval_tf, return_mask=True)
    samples = [ds[i] for i in range(len(ds))]
    return sub_df, samples


def run_t51_baselines(root: Path, data_cfg: Dict[str, Any], out_dir: Path) -> pd.DataFrame:
    print("\n=== [T5.1] XAI Reference Baselines & Area Lift ===")
    split_df = pd.read_csv(root / data_cfg["split"]["csv_path"])
    train_df = split_df[split_df["split"] == "train"].reset_index(drop=True)
    cfgs_ref = load_run_configs("resnet50", "classic", str(root / "configs"))
    eval_tf = build_transforms(cfgs_ref["aug"], data_cfg, is_train=False)
    train_ds = HAM10000Dataset(train_df, data_cfg, transform=eval_tf, return_mask=True)
    train_masks = [train_ds[i]["mask"].numpy() for i in range(len(train_ds)) if train_ds[i]["has_mask"]]
    sy, sx = fit_central_prior_sigmas(train_masks, image_size=224)
    print(f"Fitted central prior on {len(train_masks)} train masks: sigma_y={sy:.2f}, sigma_x={sx:.2f}")

    central_map = make_central_prior_map(224, sy, sx)
    _, samples = _load_xai_subset(root, data_cfg, cfgs_ref["aug"], subset_size=500)
    mean = list(data_cfg["preprocessing"]["mean"])
    std = list(data_cfg["preprocessing"]["std"])
    class_names = list(data_cfg["ham10000"]["classes"])

    base_rows = []
    area_by_id: Dict[str, float] = {}
    center_by_id: Dict[str, Dict[str, float]] = {}

    for i, s in enumerate(samples):
        if not s["has_mask"]:
            continue
        img_id = s["image_id"]
        mask = s["mask"].numpy()
        area = float((mask > 0.5).mean())
        area_by_id[img_id] = area
        rgb = _tensor_to_uint8(s["image"], mean, std)

        maps = {
            "central_prior": central_map,
            "random_smoothed": make_random_smoothed_map(224, sigma=10.0, seed=i),
            "sobel_edges": make_sobel_edge_map(rgb, 224),
        }
        for bname, smap in maps.items():
            al = compute_alignment_metrics(smap, mask, iou_threshold=0.5, pointing_margin_px=3)
            lift = compute_energy_lift(al["energy_in_mask"], mask)
            row = {
                "baseline": bname,
                "image_id": img_id,
                "dx": class_names[int(s["label"])],
                "mask_area_ratio": area,
                **al,
                "energy_lift": lift,
                "sigma_y": sy,
                "sigma_x": sx,
            }
            base_rows.append(row)
            if bname == "central_prior":
                center_by_id[img_id] = {**al, "energy_lift": lift}

    base_df = pd.DataFrame(base_rows)
    base_df.to_csv(out_dir / "xai_baselines_per_image.csv", index=False)
    base_sum = base_df.groupby("baseline")[
        ["mask_area_ratio", "energy_in_mask", "energy_lift", "iou_thresh", "iou_topk", "pointing_game"]
    ].agg(["mean", "std"]).round(4)
    base_sum.to_csv(out_dir / "xai_baselines_summary.csv")
    print(base_sum.to_string())

    # Merge lift & gain vs central_prior onto results/explainability.csv
    exp = pd.read_csv(root / "results" / "explainability.csv", low_memory=False)
    exp["target_type"] = exp["target_type"].astype(str)
    exp["mask_area_ratio"] = exp["image_id"].map(area_by_id)
    exp["energy_lift"] = exp["energy_in_mask"] / exp["mask_area_ratio"]
    for m in ("energy_in_mask", "iou_topk", "pointing_game"):
        cp_map = {iid: d[m] for iid, d in center_by_id.items()}
        exp[f"{m}_gain_vs_center"] = exp[m] - exp["image_id"].map(cp_map)

    pred = exp[exp["target_type"] == "predicted"]
    run_means = pred.groupby(["model", "aug", "seed", "method"], as_index=False)[
        ["energy_in_mask", "energy_lift", "energy_in_mask_gain_vs_center", "iou_topk", "iou_topk_gain_vs_center", "pointing_game", "pointing_game_gain_vs_center", "deletion_auc", "insertion_auc"]
    ].mean()
    agg = run_means.groupby(["model", "aug", "method"], as_index=False).agg(["mean", "std"])
    agg.columns = ["_".join([c for c in col if c]).rstrip("_") for col in agg.columns.values]
    agg.to_csv(out_dir / "xai_with_lift_summary.csv", index=False)
    return base_df


def run_t52_t55_common_and_chefer(root: Path, data_cfg: Dict[str, Any], out_dir: Path, device: torch.device) -> None:
    print("\n=== [T5.2 & T5.5] Common-Method (Grad-CAM & LayerCAM) + ViT Chefer ===")
    cfgs_ref = load_run_configs("resnet50", "classic", str(root / "configs"))
    _, samples = _load_xai_subset(root, data_cfg, cfgs_ref["aug"], subset_size=500)
    imgs_all = torch.stack([s["image"] for s in samples], dim=0)
    labels_all = [int(s["label"]) for s in samples]
    masks_all = [s["mask"].numpy() for s in samples]
    has_mask_all = [bool(s["has_mask"]) for s in samples]
    class_names = list(data_cfg["ham10000"]["classes"])
    img_ids = [s["image_id"] for s in samples]
    dxs = [class_names[int(s["label"])] for s in samples]

    perf = pd.read_csv(root / "results" / "performance.csv")
    augs_all = sorted(perf["aug"].unique())
    key_augs_layercam = {"none", "classic", "cutout_cutmix", "mixup", "guided"}

    rows_common: List[Dict[str, Any]] = []
    rows_chefer: List[Dict[str, Any]] = []

    specs = [
        ("resnet50", None, "gradcam", augs_all),
        ("efficientnet_b0", None, "gradcam", augs_all),  # conv_head (7x7)
        ("efficientnet_b0", "blocks[5]", "gradcam", augs_all),  # 14x14 parity with DeiT-Small
        ("resnet50", None, "layercam", sorted(key_augs_layercam)),
        ("efficientnet_b0", None, "layercam", sorted(key_augs_layercam)),
        ("deit_small", None, "layercam", sorted(key_augs_layercam)),
        ("deit_small", None, "chefer", augs_all),
    ]

    cached_models: Dict[str, torch.nn.Module] = {}
    t0 = time.time()
    for model_name, layer_ov, method, aug_list in specs:
        layer_tag = layer_ov if layer_ov else "default"
        cfgs = load_run_configs(model_name, "classic", str(root / "configs"))
        model_cfg = cfgs["model"]
        if model_name not in cached_models:
            cached_models[model_name] = build_model(model_cfg, pretrained_override=False).to(device)
        model = cached_models[model_name]

        for aug_name in aug_list:
            for seed in (0, 1, 2):
                rname = f"{model_name}__{aug_name}__seed{seed}"
                load_checkpoint_weights(model, str(root / "runs" / rname / "best.pt"), device)
                model.eval()

                # Predict classes once
                preds_all: List[int] = []
                with torch.no_grad():
                    for start in range(0, len(imgs_all), 64):
                        logits = model(imgs_all[start : start + 64].to(device))
                        preds_all.extend(logits.argmax(dim=-1).cpu().tolist())

                for ttype in ("predicted", "True"):
                    t_cls = preds_all if ttype == "predicted" else labels_all
                    maps = generate_attribution_maps(
                        model, model_cfg, imgs_all.to(device), t_cls, method=method, image_size=224, target_layer_override=layer_ov
                    )
                    for i in range(len(samples)):
                        if has_mask_all[i]:
                            al = compute_alignment_metrics(maps[i], masks_all[i], iou_threshold=0.5, pointing_margin_px=3)
                            lift = compute_energy_lift(al["energy_in_mask"], masks_all[i])
                        else:
                            al = {"energy_in_mask": np.nan, "iou_thresh": np.nan, "iou_topk": np.nan, "pointing_game": np.nan}
                            lift = np.nan

                        # Compute deletion/insertion on every 2nd image or all 498? Full 498 for chefer and key methods
                        compute_fid = (layer_tag == "default" and method in ("gradcam", "chefer")) or (i % 5 == 0)
                        if compute_fid:
                            fid = compute_deletion_insertion(
                                model, imgs_all[i], maps[i], t_cls[i], device, steps=50, fill_mode="blur", blur_ksize=21, blur_sigma=10.0
                            )
                        else:
                            fid = {"deletion_auc": np.nan, "insertion_auc": np.nan}
                        rec = {
                            "run_name": rname,
                            "model": model_name,
                            "layer": layer_tag,
                            "aug": aug_name,
                            "seed": seed,
                            "image_id": img_ids[i],
                            "dx": dxs[i],
                            "method": method,
                            "target_type": ttype,
                            "pred_eq_true": preds_all[i] == labels_all[i],
                            "has_mask": has_mask_all[i],
                            **al,
                            "energy_lift": lift,
                            "deletion_auc": fid["deletion_auc"],
                            "insertion_auc": fid["insertion_auc"],
                        }
                        if method == "chefer":
                            rows_chefer.append(rec)
                        else:
                            rows_common.append(rec)

        print(f"  Completed {model_name}/{method} ({layer_tag}) [{time.time()-t0:.1f}s]")

    pd.DataFrame(rows_common).to_csv(out_dir / "xai_common_method.csv", index=False)
    pd.DataFrame(rows_chefer).to_csv(out_dir / "xai_vit_chefer.csv", index=False)


def run_t53_effnet_diagnostic(root: Path, data_cfg: Dict[str, Any], out_dir: Path, device: torch.device) -> None:
    print("\n=== [T5.3] EfficientNet-B0 Diagnostic ===")
    cfgs = load_run_configs("efficientnet_b0", "classic", str(root / "configs"))
    _, samples = _load_xai_subset(root, data_cfg, cfgs["aug"], subset_size=500)
    masked = [s for s in samples if s["has_mask"]][:100]
    imgs = torch.stack([s["image"] for s in masked], dim=0).to(device)
    masks = [s["mask"].numpy() for s in masked]

    model = build_model(cfgs["model"], pretrained_override=False).to(device)
    augs = ["none", "classic", "randaug", "cutmix", "mixup", "guided", "cutout_cutmix"]
    layers = ["conv_head", "bn2", "blocks[-1]", "blocks[5]"]
    methods = ["gradcampp", "gradcam", "layercam"]

    diag_rows = []
    for aug_name in augs:
        rname = f"efficientnet_b0__{aug_name}__seed0"
        load_checkpoint_weights(model, str(root / "runs" / rname / "best.pt"), device)
        model.eval()
        with torch.no_grad():
            preds = model(imgs).argmax(dim=-1).cpu().tolist()

        for layer_name in layers:
            # Capture activation & gradient stats
            mod = resolve_module_path(model, layer_name)
            acts_buf, grads_buf = [], []

            def _fh(_m, _i, out):
                acts_buf.append(out.detach())

            def _bh(_m, _gi, go):
                grads_buf.append(go[0].detach())

            h1 = mod.register_forward_hook(_fh)
            h2 = mod.register_full_backward_hook(_bh)
            try:
                model.zero_grad(set_to_none=True)
                with torch.enable_grad():
                    logits = model(imgs[:32])
                    idx = torch.arange(32, device=device)
                    loss = logits[idx, torch.tensor(preds[:32], device=device)].sum()
                    loss.backward()
                act_t = acts_buf[0].float()
                grad_t = grads_buf[0].float()
                act_stats = {
                    "act_shape": "x".join(str(x) for x in act_t.shape[1:]),
                    "act_mean": float(act_t.mean()),
                    "act_std": float(act_t.std()),
                    "act_frac_pos": float((act_t > 0).float().mean()),
                    "grad_mean": float(grad_t.mean()),
                    "grad_abs_mean": float(grad_t.abs().mean()),
                    "grad_frac_pos": float((grad_t > 0).float().mean()),
                    "grad_frac_zero": float((grad_t.abs() < 1e-12).float().mean()),
                }
            finally:
                h1.remove()
                h2.remove()
                model.zero_grad(set_to_none=True)

            for meth in methods:
                maps = generate_attribution_maps(
                    model, cfgs["model"], imgs, preds, method=meth, image_size=224, target_layer_override=layer_name
                )
                als = [compute_alignment_metrics(maps[i], masks[i]) for i in range(len(masked))]
                lifts = [compute_energy_lift(als[i]["energy_in_mask"], masks[i]) for i in range(len(masked))]
                fids = [compute_deletion_insertion(model, imgs[i].cpu(), maps[i], preds[i], device, steps=25) for i in range(25)]
                diag_rows.append(
                    {
                        "aug": aug_name,
                        "layer": layer_name,
                        "method": meth,
                        **act_stats,
                        "energy_in_mask": float(np.mean([a["energy_in_mask"] for a in als])),
                        "energy_lift": float(np.mean(lifts)),
                        "iou_topk": float(np.mean([a["iou_topk"] for a in als])),
                        "pointing_game": float(np.mean([a["pointing_game"] for a in als])),
                        "deletion_auc_25": float(np.mean([f["deletion_auc"] for f in fids])),
                        "insertion_auc_25": float(np.mean([f["insertion_auc"] for f in fids])),
                    }
                )

        # Input * Gradient baseline (layer-free)
        imgs_req = imgs.clone().detach().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        logits = model(imgs_req)
        loss = logits[torch.arange(len(masked), device=device), torch.tensor(preds, device=device)].sum()
        loss.backward()
        ig_raw = (imgs_req.grad.detach() * imgs_req.detach()).abs().mean(dim=1).cpu().numpy()
        ig_maps = np.stack([normalize_saliency_map(cv2.GaussianBlur(m, (15, 15), 5.0), 224) for m in ig_raw], axis=0)
        als = [compute_alignment_metrics(ig_maps[i], masks[i]) for i in range(len(masked))]
        lifts = [compute_energy_lift(als[i]["energy_in_mask"], masks[i]) for i in range(len(masked))]
        fids = [compute_deletion_insertion(model, imgs[i].cpu(), ig_maps[i], preds[i], device, steps=25) for i in range(25)]
        diag_rows.append(
            {
                "aug": aug_name,
                "layer": "input",
                "method": "input_x_grad",
                "act_shape": "3x224x224",
                "act_mean": np.nan, "act_std": np.nan, "act_frac_pos": np.nan,
                "grad_mean": np.nan, "grad_abs_mean": np.nan, "grad_frac_pos": np.nan, "grad_frac_zero": np.nan,
                "energy_in_mask": float(np.mean([a["energy_in_mask"] for a in als])),
                "energy_lift": float(np.mean(lifts)),
                "iou_topk": float(np.mean([a["iou_topk"] for a in als])),
                "pointing_game": float(np.mean([a["pointing_game"] for a in als])),
                "deletion_auc_25": float(np.mean([f["deletion_auc"] for f in fids])),
                "insertion_auc_25": float(np.mean([f["insertion_auc"] for f in fids])),
            }
        )

    df = pd.DataFrame(diag_rows)
    df.to_csv(out_dir / "xai_effnet_diagnostic.csv", index=False)
    print(df[["aug", "layer", "method", "energy_in_mask", "pointing_game", "deletion_auc_25", "insertion_auc_25", "grad_frac_pos"]].head(25).to_string(index=False))


def run_t54_sanity_extended(root: Path, data_cfg: Dict[str, Any], out_dir: Path, device: torch.device) -> None:
    print("\n=== [T5.4] Extended Sanity Checks (n=200, Spearman/SSIM/HOG, +/- BN, Independent) ===")
    cfgs_ref = load_run_configs("resnet50", "classic", str(root / "configs"))
    _, samples = _load_xai_subset(root, data_cfg, cfgs_ref["aug"], subset_size=500)
    sub = [s for s in samples if s["has_mask"]][:200]
    imgs = torch.stack([s["image"] for s in sub], dim=0)

    specs = [
        ("resnet50", "gradcampp"),
        ("efficientnet_b0", "gradcampp"),
        ("efficientnet_b0", "gradcam"),
        ("deit_small", "rollout"),
        ("deit_small", "gradcam"),
        ("deit_small", "chefer"),
    ]
    rows_casc = []
    rows_indep = []
    for model_name, meth in specs:
        cfgs = load_run_configs(model_name, "classic", str(root / "configs"))
        model = build_model(cfgs["model"], pretrained_override=False).to(device)
        for aug_name in ("classic", "cutout_cutmix", "guided"):
            rname = f"{model_name}__{aug_name}__seed0"
            load_checkpoint_weights(model, str(root / "runs" / rname / "best.pt"), device)
            model.eval()
            with torch.no_grad():
                preds = []
                for start in range(0, len(imgs), 64):
                    preds.extend(model(imgs[start : start + 64].to(device)).argmax(dim=-1).cpu().tolist())

            for rand_bn in (False, True):
                variant = "with_bn_ln" if rand_bn else "conv_linear_only"
                res = run_cascading_sanity_check(
                    model, cfgs["model"], imgs, preds, method=meth,
                    fractions=[0.0, 0.25, 0.5, 0.75, 1.0], device=device, image_size=224, seed=0,
                    randomize_bn=rand_bn, return_all_metrics=True,
                )
                for frac_k, metrics_d in res.items():
                    rows_casc.append({
                        "model": model_name, "aug": aug_name, "method": meth, "variant": variant,
                        "fraction": frac_k, **metrics_d, "n_images": len(sub),
                    })

            indep = run_independent_sanity_check(
                model, cfgs["model"], imgs, preds, method=meth, device=device, image_size=224, seed=0, n_bands=4, randomize_bn=False
            )
            for band_k, metrics_d in indep.items():
                rows_indep.append({
                    "model": model_name, "aug": aug_name, "method": meth, "band": band_k, **metrics_d, "n_images": len(sub),
                })

    pd.DataFrame(rows_casc).to_csv(out_dir / "xai_sanity_extended.csv", index=False)
    pd.DataFrame(rows_indep).to_csv(out_dir / "xai_sanity_independent.csv", index=False)


def run_t56_correlations(root: Path, out_dir: Path) -> None:
    print("\n=== [T5.6] Intra-architecture & Mixed-model XAI-Performance Correlations ===")
    perf = pd.read_csv(root / "results" / "performance.csv")
    test_df = perf[perf["split"] == "test"][["run_name", "model", "aug", "seed", "macro_f1", "balanced_accuracy", "mel_recall", "ece"]]
    exp = pd.read_csv(root / "results" / "explainability.csv", low_memory=False)
    exp["target_type"] = exp["target_type"].astype(str)
    pred = exp[exp["target_type"] == "predicted"].copy()

    # Load mask area ratio for lift
    base_df = pd.read_csv(out_dir / "xai_baselines_per_image.csv")
    area_map = base_df.set_index("image_id")["mask_area_ratio"].to_dict()
    pred["mask_area_ratio"] = pred["image_id"].map(area_map)
    pred["energy_lift"] = pred["energy_in_mask"] / pred["mask_area_ratio"]

    run_xai = pred.groupby(["run_name", "model", "aug", "seed"], as_index=False)[["energy_in_mask", "energy_lift", "iou_topk"]].mean()
    merged = run_xai.merge(test_df, on=["run_name", "model", "aug", "seed"], how="inner")

    rows = []
    # 1. Intra-architecture Spearman (n=36 runs per model, AND n=12 policy means)
    for model_name, grp in merged.groupby("model"):
        pol_grp = grp.groupby("aug", as_index=False)[["energy_in_mask", "energy_lift", "iou_topk", "macro_f1", "balanced_accuracy", "mel_recall", "ece"]].mean()
        for level, df_lvl in (("run_level_n36", grp), ("policy_mean_n12", pol_grp)):
            for align_m in ("energy_in_mask", "energy_lift", "iou_topk"):
                for perf_m in ("macro_f1", "balanced_accuracy", "mel_recall", "ece"):
                    rho, p = spearmanr(df_lvl[align_m], df_lvl[perf_m])
                    rows.append({
                        "scope": model_name, "analysis": level, "align_metric": align_m, "perf_metric": perf_m,
                        "n": len(df_lvl), "rho_or_beta": float(rho), "r2_full": np.nan, "p_brut": float(p),
                    })

    # 2. Fixed-effects OLS controlling for model + aug across n=108 runs
    for align_m in ("energy_in_mask", "energy_lift", "iou_topk"):
        for perf_m in ("macro_f1", "balanced_accuracy", "mel_recall", "ece"):
            fit = smf.ols(f"{perf_m} ~ {align_m} + C(model) + C(aug)", data=merged).fit()
            rows.append({
                "scope": "all_models_fixed_effects", "analysis": "ols_model_aug_fe",
                "align_metric": align_m, "perf_metric": perf_m,
                "n": len(merged), "rho_or_beta": float(fit.params[align_m]), "r2_full": float(fit.rsquared),
                "p_brut": float(fit.pvalues[align_m]),
            })

    corr_df = pd.DataFrame(rows)
    _, corr_df["p_adj_bh"], _, _ = multipletests(corr_df["p_brut"].to_numpy(), alpha=0.05, method="fdr_bh")
    corr_df["significant_05_bh"] = corr_df["p_adj_bh"] < 0.05
    corr_df.to_csv(out_dir / "xai_correlations_v2.csv", index=False)
    print(corr_df[corr_df["align_metric"] == "iou_topk"].round(4).to_string(index=False))


def run_t57_shortcut_controls(root: Path, data_cfg: Dict[str, Any], out_dir: Path, device: torch.device) -> None:
    print("\n=== [T5.7] Shortcut Controls (random/permuted masks, blur/noise, dilated background) ===")
    cfgs_ref = load_run_configs("resnet50", "classic", str(root / "configs"))
    _, samples = _load_xai_subset(root, data_cfg, cfgs_ref["aug"], subset_size=500)
    valid = [s for s in samples if s["has_mask"]]
    n = len(valid)
    mean = list(data_cfg["preprocessing"]["mean"])
    std = list(data_cfg["preprocessing"]["std"])
    classes = list(data_cfg["ham10000"]["classes"])
    labels = np.array([int(s["label"]) for s in valid], dtype=np.int64)

    # Pre-build permuted masks of similar area (nearest-area different image)
    areas = np.array([float(s["mask"].sum().item()) for s in valid])
    order_a = np.argsort(areas)
    perm_masks = [None] * n
    for pos, idx in enumerate(order_a):
        partner_pos = pos + 1 if pos + 1 < n else pos - 1
        perm_masks[idx] = valid[int(order_a[partner_pos])]["mask"].numpy()

    rng = np.random.default_rng(0)
    rand_masks = [make_random_same_area_mask(s["mask"].numpy(), rng) for s in valid]
    bg_disjoint_masks = [make_bg_disjoint_same_area_mask(s["mask"].numpy(), rng) for s in valid]

    # Pre-build intervened tensors once in RAM (~495 * 9 modes)
    modes = [
        "original",
        "lesion_masked_telea",
        "lesion_masked_blur",
        "lesion_masked_noise",
        "random_box_same_area_telea",
        "permuted_mask_same_area_telea",
        "bg_disjoint_same_area_telea",
        "background_only",
        "background_only_dilated10",
    ]
    tensors_by_mode: Dict[str, torch.Tensor] = {}
    for mode in modes:
        imgs_m = []
        for i, s in enumerate(valid):
            img = s["image"]
            if mode == "original":
                imgs_m.append(img)
            elif mode == "random_box_same_area_telea":
                imgs_m.append(apply_shortcut_intervention(img, rand_masks[i], "lesion_masked_telea", mean, std, 5, rng))
            elif mode == "permuted_mask_same_area_telea":
                imgs_m.append(apply_shortcut_intervention(img, perm_masks[i], "lesion_masked_telea", mean, std, 5, rng))
            elif mode == "bg_disjoint_same_area_telea":
                imgs_m.append(apply_shortcut_intervention(img, bg_disjoint_masks[i], "lesion_masked_telea", mean, std, 5, rng))
            else:
                imgs_m.append(apply_shortcut_intervention(img, s["mask"].numpy(), mode, mean, std, 5, rng))
        tensors_by_mode[mode] = torch.stack(imgs_m, dim=0)
    print(f"Prebuilt {len(modes)} intervention tensor sets (n={n})")

    perf = pd.read_csv(root / "results" / "performance.csv")
    augs_all = sorted(perf["aug"].unique())
    rows = []
    t0 = time.time()
    for model_name in ("resnet50", "efficientnet_b0", "deit_small"):
        cfgs = load_run_configs(model_name, "classic", str(root / "configs"))
        model = build_model(cfgs["model"], pretrained_override=False).to(device)
        for aug_name in augs_all:
            for seed in (0, 1, 2):
                rname = f"{model_name}__{aug_name}__seed{seed}"
                load_checkpoint_weights(model, str(root / "runs" / rname / "best.pt"), device)
                model.eval()
                orig_f1, orig_bal = None, None
                for mode in modes:
                    xt = tensors_by_mode[mode]
                    probs_l = []
                    with torch.no_grad():
                        for start in range(0, n, 64):
                            xb = xt[start : start + 64].to(device)
                            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                                probs_l.append(F.softmax(model(xb).float(), dim=-1).cpu().numpy())
                    probs = np.concatenate(probs_l, axis=0)
                    m = compute_classification_metrics(probs, labels, classes, ece_bins=15)
                    if mode == "original":
                        orig_f1, orig_bal = m["macro_f1"], m["balanced_accuracy"]
                    rows.append({
                        "run_name": rname, "model": model_name, "aug": aug_name, "seed": seed,
                        "mode": mode, "n_samples": n,
                        "accuracy": m["accuracy"], "balanced_accuracy": m["balanced_accuracy"],
                        "macro_f1": m["macro_f1"], "mel_recall": m["mel_recall"],
                        "delta_macro_f1": m["macro_f1"] - float(orig_f1),
                        "delta_balanced_accuracy": m["balanced_accuracy"] - float(orig_bal),
                    })
        print(f"  Shortcut controls done for {model_name} [{time.time()-t0:.1f}s]")

    sc_df = pd.DataFrame(rows)
    sc_df.to_csv(out_dir / "shortcuts_controls.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stages", nargs="+", default=["t51", "t53", "t54", "t56", "t57", "t52_t55"])
    parser.add_argument("--out-dir", type=str, default="results_v2")
    args = parser.parse_args()

    t0 = time.time()
    root = Path(__file__).resolve().parents[1]
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    data_cfg = load_yaml(root / "configs" / "data.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if "t51" in args.stages:
        run_t51_baselines(root, data_cfg, out_dir)
    if "t53" in args.stages:
        run_t53_effnet_diagnostic(root, data_cfg, out_dir, device)
    if "t54" in args.stages:
        run_t54_sanity_extended(root, data_cfg, out_dir, device)
    if "t56" in args.stages:
        run_t56_correlations(root, out_dir)
    if "t57" in args.stages:
        run_t57_shortcut_controls(root, data_cfg, out_dir, device)
    if "t52_t55" in args.stages:
        run_t52_t55_common_and_chefer(root, data_cfg, out_dir, device)

    plan_hash = hashlib.sha256((root / "output" / "analysis_plan.md").read_bytes()).hexdigest()
    exp_hash = hashlib.sha256((root / "configs" / "explain.yaml").read_bytes()).hexdigest()
    with open(root / "output" / "run_log.csv", "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
            datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            f"Phase5_{','.join(args.stages)}",
            f"python scripts/run_phase5_xai.py --stages {' '.join(args.stages)}",
            "0-2",
            "ham10000_xai_subset(n=498/495)",
            f"{time.time() - t0:.1f}",
            f"explain:{exp_hash[:12]}",
            plan_hash,
            "Phase 5 XAI baselines, common method, EffNet diag, sanity, ViT Chefer, correlations, shortcut controls",
        ])
    print(f"Phase 5 stages {args.stages} complete in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
