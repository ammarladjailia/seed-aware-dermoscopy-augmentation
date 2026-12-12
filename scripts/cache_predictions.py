"""Cache per-image softmax probabilities on HAM10000 test and deduplicated ISIC 2019 for cluster bootstrap."""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.eval.metrics import compute_classification_metrics
from src.models.factory import build_model, load_checkpoint_weights
from src.utils.config import load_run_configs, load_yaml


def _preload_npy_tensors(image_ids, cache_dir: Path, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    n = len(image_ids)
    imgs_t = torch.empty((n, 3, 224, 224), dtype=torch.float32)
    for i, img_id in enumerate(image_ids):
        arr = np.load(cache_dir / f"{img_id}.npy")
        imgs_t[i] = torch.from_numpy(arr).permute(2, 0, 1).float().div_(255.0).sub_(mean).div_(std)
    return imgs_t


def _predict_tensor(model, imgs_t: torch.Tensor, device: torch.device, batch_size: int = 64) -> np.ndarray:
    probs_list = []
    n = imgs_t.shape[0]
    use_amp = device.type == "cuda"
    with torch.no_grad():
        for start in range(0, n, batch_size):
            xb = imgs_t[start : start + batch_size].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
                p = F.softmax(model(xb).float(), dim=-1).cpu().numpy()
            probs_list.append(p)
    return np.concatenate(probs_list, axis=0).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="results_v2/predictions")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    t0 = time.time()
    root = Path(__file__).resolve().parents[1]
    data_cfg = load_yaml(root / "configs" / "data.yaml")
    classes = list(data_cfg["ham10000"]["classes"])
    class_to_idx = {c: i for i, c in enumerate(classes)}

    mean = torch.tensor(data_cfg["preprocessing"]["mean"], dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(data_cfg["preprocessing"]["std"], dtype=torch.float32).view(3, 1, 1)

    out_dir = root / args.out_dir
    (out_dir / "ham_test").mkdir(parents=True, exist_ok=True)
    (out_dir / "isic2019_dedup").mkdir(parents=True, exist_ok=True)

    # Load manifests
    split_df = pd.read_csv(root / data_cfg["split"]["csv_path"])
    ham_test_df = split_df[split_df["split"] == "test"].reset_index(drop=True)
    ham_test_df["label"] = [class_to_idx[dx] for dx in ham_test_df["dx"]]
    ham_test_df["cluster_id"] = ham_test_df["lesion_id"].astype(str)
    ham_test_df[["image_id", "lesion_id", "cluster_id", "dx", "label"]].to_csv(
        out_dir / "ham_test_manifest.csv", index=False
    )

    isic_df = pd.read_csv(root / "output" / "isic2019_dedup_manifest.csv")
    isic_meta = pd.read_csv(root / data_cfg["isic2019"]["metadata_csv"])
    isic_df = isic_df.merge(
        isic_meta[["image", "lesion_id"]], left_on="image_id", right_on="image", how="left", suffixes=("", "_meta")
    )
    if "lesion_id_meta" in isic_df.columns:
        isic_df["lesion_id"] = isic_df["lesion_id"].fillna(isic_df["lesion_id_meta"])
    isic_df["label"] = [class_to_idx[dx] for dx in isic_df["dx"]]
    has_lid = isic_df["lesion_id"].notna() & (isic_df["lesion_id"].astype(str).str.strip() != "")
    isic_df["cluster_id"] = np.where(has_lid, isic_df["lesion_id"].astype(str), isic_df["image_id"].astype(str))
    isic_df["has_lesion_id"] = has_lid
    isic_df[["image_id", "lesion_id", "cluster_id", "has_lesion_id", "dx", "label"]].to_csv(
        out_dir / "isic2019_dedup_manifest.csv", index=False
    )

    print(
        f"Manifests: ham_test={len(ham_test_df)} ({ham_test_df['cluster_id'].nunique()} clusters), "
        f"isic2019_dedup={len(isic_df)} ({isic_df['cluster_id'].nunique()} clusters, "
        f"with_lesion_id={int(has_lid.sum())})"
    )

    ham_t = _preload_npy_tensors(
        ham_test_df["image_id"].tolist(), root / "data" / "cache" / "images_224", mean, std
    )
    isic_t = _preload_npy_tensors(
        isic_df["image_id"].tolist(), root / "data" / "cache" / "isic2019_224", mean, std
    )
    print(f"Preloaded tensors in {time.time() - t0:.1f}s")

    perf_df = pd.read_csv(root / "results" / "performance.csv")
    perf_test = perf_df[perf_df["split"] == "test"].set_index("run_name")
    run_names = sorted(perf_df["run_name"].unique())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cached_models = {}
    max_f1_diff = 0.0
    ham_labels = ham_test_df["label"].to_numpy(dtype=np.int64)

    t1 = time.time()
    for i, rname in enumerate(run_names):
        parts = rname.split("__")
        model_name, aug_name = parts[0], parts[1]
        if model_name not in cached_models:
            cfgs = load_run_configs(model_name, aug_name, str(root / "configs"))
            cached_models[model_name] = build_model(cfgs["model"], pretrained_override=False).to(device)
        model = cached_models[model_name]
        load_checkpoint_weights(model, str(root / "runs" / rname / "best.pt"), device)
        model.eval()

        ham_out = out_dir / "ham_test" / f"{rname}.npy"
        isic_out = out_dir / "isic2019_dedup" / f"{rname}.npy"

        p_ham = _predict_tensor(model, ham_t, device, batch_size=args.batch_size)
        np.save(ham_out, p_ham)

        # Verify against archived performance.csv
        m_ham = compute_classification_metrics(p_ham, ham_labels, classes, ece_bins=15)
        f1_diff = abs(m_ham["macro_f1"] - float(perf_test.loc[rname, "macro_f1"]))
        max_f1_diff = max(max_f1_diff, f1_diff)

        p_isic = _predict_tensor(model, isic_t, device, batch_size=args.batch_size)
        np.save(isic_out, p_isic)

        if (i + 1) % 22 == 0 or i == len(run_names) - 1:
            print(f"  Cached {i+1}/{len(run_names)} runs ({time.time()-t1:.1f}s), max_ham_f1_diff={max_f1_diff:.6f}")

    print(f"Done caching all {len(run_names)} runs in {time.time()-t0:.1f}s. max_ham_f1_diff={max_f1_diff:.6f}")


if __name__ == "__main__":
    main()
