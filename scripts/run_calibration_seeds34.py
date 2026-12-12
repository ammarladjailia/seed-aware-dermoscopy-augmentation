"""Temperature scaling for seeds 3-4 of EfficientNet-B0 and DeiT-Small (runs_v2/phase6).

Same procedure as run_t47_temperature_scaling in run_phase4_calibration.py (HAM val -> fit T ->
HAM test and ISIC 2019 dedup), applied to the 48 phase-6 checkpoints, so that calibration is
reported over 5 seeds for all three backbones. Writes results_v2/phase6/temperature_scaling_seeds34.csv
and the merged results_v2/phase6/temperature_scaling_all_seeds.csv; the original phase-4 CSV is not modified.

As a sanity check, raw test probabilities are compared with the cached phase-6 predictions.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.dataset import HAM10000Dataset
from src.data.preprocessing import build_transforms
from src.eval.calibration import apply_temperature_scaling, compute_brier_score, compute_ece, fit_temperature
from src.eval.external import ISIC2019Dataset
from src.models.factory import build_model, load_checkpoint_weights
from src.utils.config import load_run_configs, load_yaml
from src.utils.pipeline_io import append_run_log, load_isic_dedup_df, predict_logits_loader


def main() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parents[1]
    data_cfg = load_yaml(root / "configs" / "data.yaml")
    train_cfg = load_yaml(root / "configs" / "train.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    split_df = pd.read_csv(root / data_cfg["split"]["csv_path"])
    val_df = split_df[split_df["split"] == "val"].reset_index(drop=True)
    test_df = split_df[split_df["split"] == "test"].reset_index(drop=True)
    isic_df = load_isic_dedup_df(root, data_cfg)

    eval_tf = build_transforms(load_run_configs("resnet50", "classic", str(root / "configs"))["aug"], data_cfg, is_train=False)
    bs, nw = int(train_cfg["batch_size"]), int(train_cfg["num_workers"])
    num_classes = len(data_cfg["ham10000"]["classes"])
    ece_bins = int(train_cfg["eval"]["ece_bins"])

    def loader(ds):
        return DataLoader(ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True)

    val_loader = loader(HAM10000Dataset(val_df, data_cfg, transform=eval_tf, return_mask=False))
    loaders = {"ham_test": loader(HAM10000Dataset(test_df, data_cfg, transform=eval_tf, return_mask=False)),
               "isic2019_dedup": loader(ISIC2019Dataset(isic_df, data_cfg, transform=eval_tf))}

    run_dir = root / "runs_v2" / "phase6"
    pred_dir = root / "results_v2" / "phase6" / "predictions"
    models = {}
    rows = []
    for rdir in sorted(p for p in run_dir.iterdir() if (p / "best.pt").exists()):
        rname = rdir.name
        model_name, aug_name, seed = rname.split("__")[0], rname.split("__")[1], int(rname.split("__")[2][4:])
        if model_name not in models:
            mcfg = load_run_configs(model_name, aug_name, str(root / "configs"))["model"]
            models[model_name] = build_model(mcfg, pretrained_override=False).to(device)
        model = models[model_name]
        load_checkpoint_weights(model, str(rdir / "best.pt"), device)
        model.eval()

        val_logits, val_labels = predict_logits_loader(model, val_loader, device)
        temp = fit_temperature(val_logits, val_labels)
        for dom, ld in loaders.items():
            logits, labels = predict_logits_loader(model, ld, device)
            p_raw = apply_temperature_scaling(logits, 1.0)
            p_ts = apply_temperature_scaling(logits, temp)
            cached = pred_dir / dom / f"{rname}.npy"
            max_diff = float(np.abs(np.load(cached) - np.asarray(p_raw)).max()) if cached.exists() else float("nan")
            rows.append({"run_name": rname, "model": model_name, "aug": aug_name, "seed": seed, "domain": dom,
                         "temperature": temp,
                         "ece_raw": compute_ece(p_raw, labels, n_bins=ece_bins)["ece"],
                         "ece_ts": compute_ece(p_ts, labels, n_bins=ece_bins)["ece"],
                         "brier_raw": compute_brier_score(p_raw, labels, num_classes),
                         "brier_ts": compute_brier_score(p_ts, labels, num_classes),
                         "max_abs_diff_vs_cache": max_diff})
            rows[-1]["ece_delta"] = rows[-1]["ece_ts"] - rows[-1]["ece_raw"]
        print(f"{rname}: T={temp:.3f}  cache diff={rows[-1]['max_abs_diff_vs_cache']:.2e}", flush=True)

    new = pd.DataFrame(rows)
    out = root / "results_v2" / "phase6"
    new.to_csv(out / "temperature_scaling_seeds34.csv", index=False)
    old = pd.read_csv(root / "results_v2" / "phase4" / "temperature_scaling.csv")
    merged = pd.concat([old, new[old.columns]], ignore_index=True)
    assert not merged.duplicated(["run_name", "domain"]).any()
    merged.to_csv(out / "temperature_scaling_all_seeds.csv", index=False)
    print("seeds per model:", merged.groupby("model")["seed"].nunique().to_dict(), f"({time.time() - t0:.0f}s)")
    append_run_log(root=root, phase_task="Calibration_seeds34",
                   command_or_artifact="python scripts/run_calibration_seeds34.py", seed="3-4",
                   split="ham_val+test+isic2019_dedup", duration_s=time.time() - t0, config_hash="n/a",
                   notes="Temperature scaling for EfficientNet-B0/DeiT-Small seeds 3-4 (phase6 checkpoints)")


if __name__ == "__main__":
    main()
