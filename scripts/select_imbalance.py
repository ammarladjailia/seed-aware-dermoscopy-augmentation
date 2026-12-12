"""Select imbalance strategy on validation metrics and log to results/hparam_search.csv."""

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from src.utils.config import load_yaml, save_yaml


def main() -> None:
    runs = [
        ("weighted_sampler", Path("runs/resnet50__classic__seed0/metrics.json")),
        ("weighted_loss", Path("runs/resnet50__classic__wloss__seed0/metrics.json")),
    ]
    rows = []
    for strategy, mp in runs:
        if not mp.exists():
            raise FileNotFoundError(f"Missing metrics file: {mp}")
        with open(mp, "r", encoding="utf-8") as f:
            val_m = json.load(f)["val"]
        rows.append(
            {
                "experiment": "imbalance_strategy",
                "model": "resnet50",
                "aug": "classic",
                "seed": 0,
                "param_name": "imbalance.strategy",
                "param_value": strategy,
                "val_macro_f1": val_m["macro_f1"],
                "val_balanced_accuracy": val_m["balanced_accuracy"],
                "val_mel_recall": val_m["mel_recall"],
                "val_ece": val_m["ece"],
            }
        )

    df = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False)
    best_strategy = str(df.iloc[0]["param_value"])
    df["selected"] = df["param_value"] == best_strategy

    out_csv = Path("results/hparam_search.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    train_cfg = load_yaml("configs/train.yaml")
    train_cfg["imbalance"]["strategy"] = best_strategy
    save_yaml(train_cfg, "configs/train.yaml")

    # Clean up temporary __wloss row from performance.csv
    perf_csv = Path("results/performance.csv")
    if best_strategy == "weighted_loss":
        shutil.rmtree("runs/resnet50__classic__seed0", ignore_errors=True)
        shutil.move("runs/resnet50__classic__wloss__seed0", "runs/resnet50__classic__seed0")
        shutil.rmtree("runs/resnet50__none__seed0", ignore_errors=True)
        if perf_csv.exists():
            pdf = pd.read_csv(perf_csv)
            pdf = pdf[~pdf["run_name"].isin(["resnet50__none__seed0", "resnet50__classic__seed0"])]
            pdf.loc[pdf["run_name"] == "resnet50__classic__wloss__seed0", "aug"] = "classic"
            pdf.loc[pdf["run_name"] == "resnet50__classic__wloss__seed0", "run_name"] = "resnet50__classic__seed0"
            pdf.to_csv(perf_csv, index=False)
    else:
        shutil.rmtree("runs/resnet50__classic__wloss__seed0", ignore_errors=True)
        if perf_csv.exists():
            pdf = pd.read_csv(perf_csv)
            pdf = pdf[pdf["run_name"] != "resnet50__classic__wloss__seed0"]
            pdf.to_csv(perf_csv, index=False)

    print(f"Selected imbalance strategy on val macro_f1: {best_strategy}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
