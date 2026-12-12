"""CLI script to run explainability evaluation on the test split for a trained run."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from src.data.dataset import HAM10000Dataset
from src.data.preprocessing import build_transforms
from src.explain.alignment import compute_alignment_metrics
from src.explain.attribution import generate_attribution_maps
from src.explain.fidelity import compute_deletion_insertion
from src.explain.robustness import compute_robustness_metrics
from src.explain.sanity import run_cascading_sanity_check
from src.explain.shortcuts import evaluate_shortcuts
from src.models.factory import build_model, load_checkpoint_weights
from src.utils.config import load_yaml
from src.utils.repro import set_seed


def _stratified_subset(df: pd.DataFrame, subset_size: int, seed: int) -> pd.DataFrame:
    """Sample a stratified subset of test images preserving class proportions."""
    if subset_size <= 0 or subset_size >= len(df):
        return df.reset_index(drop=True)
    parts = []
    for _, grp in df.groupby("dx"):
        n = max(1, int(round(subset_size * len(grp) / len(df))))
        n = min(n, len(grp))
        parts.append(grp.sample(n=n, random_state=seed))
    return pd.concat(parts, ignore_index=True).head(subset_size)


def _upsert_explain_csv(
    new_rows: List[Dict[str, Any]],
    run_name: str,
    csv_path: Path,
    summary_path: Path,
) -> None:
    """Update results/explainability.csv and regenerate explainability_summary.csv."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame(new_rows)
    if csv_path.exists():
        old_df = pd.read_csv(csv_path)
        old_df = old_df[old_df["run_name"] != run_name]
        df = pd.concat([old_df, new_df], ignore_index=True)
    else:
        df = new_df
    df.to_csv(csv_path, index=False)

    num_cols = [
        c
        for c in df.columns
        if c not in {"run_name", "model", "aug", "seed", "image_id", "dx", "method", "target_type", "has_mask"}
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    agg_rows: List[Dict[str, Any]] = []
    for (m, a, meth, ttype), grp in df.groupby(["model", "aug", "method", "target_type"]):
        r: Dict[str, Any] = {
            "model": m,
            "aug": a,
            "method": meth,
            "target_type": ttype,
            "n_rows": len(grp),
        }
        for col in num_cols:
            r[f"{col}_mean"] = float(grp[col].mean())
            r[f"{col}_std"] = float(grp[col].std(ddof=1)) if len(grp) > 1 else 0.0
        agg_rows.append(r)
    pd.DataFrame(agg_rows).to_csv(summary_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run explainability suite on test set")
    parser.add_argument("--run", type=str, required=True, help="Path to run directory")
    parser.add_argument("--explain-cfg", type=str, default="configs/explain.yaml")
    parser.add_argument("--methods", type=str, default=None, help="Comma-separated methods override")
    parser.add_argument("--subset", type=int, default=None, help="Override subset_size (0 = full)")
    parser.add_argument("--skip-sanity", action="store_true")
    args = parser.parse_args()

    run_dir = Path(args.run)
    cfg = load_yaml(run_dir / "config.yaml")
    explain_cfg = load_yaml(args.explain_cfg)

    data_cfg = cfg["data"]
    train_cfg = cfg["train"]
    model_cfg = cfg["model"]
    aug_cfg = cfg["aug"]
    run_name = str(cfg["run_name"])
    seed = int(cfg["seed"])

    set_seed(int(explain_cfg["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(model_cfg, pretrained_override=False).to(device)
    model = load_checkpoint_weights(model, str(run_dir / "best.pt"), device)
    model.eval()

    arch_family = model_cfg.get("arch_family", "cnn")
    if args.methods:
        methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    else:
        methods = list(explain_cfg["methods"][arch_family])

    subset_size = int(explain_cfg["subset_size"]) if args.subset is None else int(args.subset)
    if cfg.get("debug", False):
        subset_size = min(20, subset_size if subset_size > 0 else 20)

    split_df = pd.read_csv(data_cfg["split"]["csv_path"])
    test_df = split_df[split_df["split"] == "test"].reset_index(drop=True)
    test_df = _stratified_subset(test_df, subset_size, int(explain_cfg["seed"]))

    eval_tf = build_transforms(aug_cfg, data_cfg, is_train=False)
    ds = HAM10000Dataset(test_df, data_cfg, transform=eval_tf, return_mask=True)

    image_size = int(data_cfg["preprocessing"]["image_size"])
    mean = list(data_cfg["preprocessing"]["mean"])
    std = list(data_cfg["preprocessing"]["std"])
    class_names = list(data_cfg["ham10000"]["classes"])

    align_cfg = explain_cfg["alignment"]
    fid_cfg = explain_cfg["fidelity"]
    rob_cfg = explain_cfg["robustness"]
    target_types = list(explain_cfg["targets"])

    rows: List[Dict[str, Any]] = []
    for idx in tqdm(range(len(ds)), desc=f"[Explain {run_name}]"):
        sample = ds[idx]
        img = sample["image"]
        mask_np = sample["mask"].numpy()
        has_mask = bool(sample["has_mask"])
        true_cls = int(sample["label"])

        with torch.no_grad():
            logits = model(img.unsqueeze(0).to(device))
            pred_cls = int(logits.argmax(dim=-1).item())

        for method in methods:
            for ttype in target_types:
                t_cls = pred_cls if ttype == "predicted" else true_cls
                sal = generate_attribution_maps(
                    model, model_cfg, img.unsqueeze(0).to(device), [t_cls], method=method, image_size=image_size
                )[0]

                if has_mask:
                    align = compute_alignment_metrics(
                        sal,
                        mask_np,
                        iou_threshold=float(align_cfg["iou_threshold"]),
                        pointing_margin_px=int(align_cfg["pointing_margin_px"]),
                    )
                else:
                    align = {
                        "energy_in_mask": float("nan"),
                        "iou_thresh": float("nan"),
                        "iou_topk": float("nan"),
                        "pointing_game": float("nan"),
                    }

                fid = compute_deletion_insertion(
                    model,
                    img,
                    sal,
                    t_cls,
                    device,
                    steps=int(fid_cfg["steps"]),
                    fill_mode=str(fid_cfg["fill_mode"]),
                    blur_ksize=int(fid_cfg["blur_ksize"]),
                    blur_sigma=float(fid_cfg["blur_sigma"]),
                )

                rob = compute_robustness_metrics(
                    model,
                    model_cfg,
                    img,
                    sal,
                    t_cls,
                    method=method,
                    device=device,
                    noise_sigma=float(rob_cfg["noise_sigma"]),
                    shift_px=int(rob_cfg["shift_px"]),
                    image_size=image_size,
                    seed=idx,
                )

                rows.append(
                    {
                        "run_name": run_name,
                        "model": model_cfg["name"],
                        "aug": aug_cfg["name"],
                        "seed": seed,
                        "image_id": sample["image_id"],
                        "dx": class_names[true_cls],
                        "method": method,
                        "target_type": ttype,
                        "has_mask": has_mask,
                        **align,
                        "deletion_auc": fid["deletion_auc"],
                        "insertion_auc": fid["insertion_auc"],
                        **rob,
                    }
                )

    results_dir = Path(train_cfg["paths"]["results_dir"])
    if not cfg.get("debug", False):
        _upsert_explain_csv(
            rows,
            run_name,
            results_dir / "explainability.csv",
            results_dir / "explainability_summary.csv",
        )

    # Shortcut tests on the same test subset
    sc_cfg = explain_cfg["shortcuts"]
    shortcut_res = evaluate_shortcuts(
        model,
        ds,
        device=device,
        class_names=class_names,
        mean=mean,
        std=std,
        modes=list(sc_cfg["modes"]),
        batch_size=int(explain_cfg["batch_size"]),
        inpaint_radius=int(sc_cfg["inpaint_radius"]),
        ece_bins=int(train_cfg["eval"]["ece_bins"]),
    )

    # Sanity checks (Adebayo) on a subset of samples
    sanity_res = {}
    san_cfg = explain_cfg["sanity_checks"]
    if san_cfg.get("enabled", True) and not args.skip_sanity:
        n_san = min(int(san_cfg["num_samples"]), len(ds))
        san_imgs = torch.stack([ds[i]["image"] for i in range(n_san)], dim=0)
        with torch.no_grad():
            san_preds = model(san_imgs.to(device)).argmax(dim=-1).cpu().tolist()
        for method in methods:
            sanity_res[method] = run_cascading_sanity_check(
                model,
                model_cfg,
                san_imgs,
                san_preds,
                method=method,
                fractions=list(san_cfg["fractions"]),
                device=device,
                image_size=image_size,
                seed=int(explain_cfg["seed"]),
            )

    explain_out = {
        "run_name": run_name,
        "subset_size": len(ds),
        "methods": methods,
        "shortcuts": shortcut_res,
        "sanity_checks": sanity_res,
    }
    with open(run_dir / "explain_summary.json", "w", encoding="utf-8") as f:
        json.dump(explain_out, f, indent=2)

    if not cfg.get("debug", False):
        sc_rows = []
        for mode_name, vals in shortcut_res.items():
            sc_rows.append(
                {
                    "run_name": run_name,
                    "model": model_cfg["name"],
                    "aug": aug_cfg["name"],
                    "seed": seed,
                    "mode": mode_name,
                    **vals,
                }
            )
        sc_csv = results_dir / "shortcuts.csv"
        sc_df_new = pd.DataFrame(sc_rows)
        if sc_csv.exists():
            sc_old = pd.read_csv(sc_csv)
            sc_old = sc_old[sc_old["run_name"] != run_name]
            sc_df_new = pd.concat([sc_old, sc_df_new], ignore_index=True)
        sc_df_new.to_csv(sc_csv, index=False)

    print(f"[{run_name}] Explainability complete -> {run_dir / 'explain_summary.json'}")


if __name__ == "__main__":
    main()
