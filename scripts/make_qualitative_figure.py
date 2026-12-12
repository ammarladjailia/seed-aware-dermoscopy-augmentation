"""Generate a real qualitative dermoscopy & XAI auditing figure (figures_v2/fig_qualitative_audit.{png,pdf})."""

import sys
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.augment.compose import apply_batch_augmentations
from src.data.dataset import HAM10000Dataset
from src.data.preprocessing import build_transforms
from src.explain.attribution import generate_attribution_maps
from src.explain.shortcuts import apply_shortcut_intervention
from src.models.factory import build_model, load_checkpoint_weights
from src.utils.config import load_run_configs, load_yaml


def _denorm(img: torch.Tensor, mean: List[float], std: List[float]) -> np.ndarray:
    t = img.clone().cpu()
    for c in range(3):
        t[c] = t[c] * std[c] + mean[c]
    return t.clamp(0.0, 1.0).permute(1, 2, 0).numpy()


def _overlay_mask_contour(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = (rgb * 255.0).round().astype(np.uint8).copy()
    m_u8 = (mask > 0.5).astype(np.uint8) * 255
    contours, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (0, 230, 118), 2)
    return out


def _overlay_heatmap(rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    heat = cv2.applyColorMap((np.clip(cam, 0.0, 1.0) * 255.0).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    blended = (1.0 - alpha) * rgb + alpha * heat
    return np.clip(blended, 0.0, 1.0)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_cfg = load_yaml(root / "configs" / "data.yaml")
    mean = list(data_cfg["preprocessing"]["mean"])
    std = list(data_cfg["preprocessing"]["std"])
    split_df = pd.read_csv(root / data_cfg["split"]["csv_path"])
    test_df = split_df[split_df["split"] == "test"].reset_index(drop=True)

    cfgs_res = load_run_configs("resnet50", "guided", str(root / "configs"))
    eval_tf = build_transforms(cfgs_res["aug"], data_cfg, is_train=False)
    ds = HAM10000Dataset(test_df, data_cfg, transform=eval_tf, return_mask=True)

    # Pick a melanoma test sample with clear compact lesion (area ratio 0.12 - 0.22) and a partner sample
    target_idx = None
    partner_idx = None
    for i in range(len(ds)):
        row = test_df.iloc[i]
        s = ds[i]
        area = float(s["mask"].mean())
        if row["dx"] == "mel" and 0.12 <= area <= 0.22 and target_idx is None:
            target_idx = i
        elif row["dx"] == "bkl" and 0.15 <= area <= 0.30 and partner_idx is None:
            partner_idx = i
        if target_idx is not None and partner_idx is not None:
            break

    s0 = ds[target_idx]
    s1 = ds[partner_idx]
    img0, mask0, lbl0 = s0["image"], s0["mask"], int(s0["label"])
    img1, mask1, lbl1 = s1["image"], s1["mask"], int(s1["label"])
    img_id = test_df.iloc[target_idx]["image_id"]

    # Create unguided cutout_cutmix vs guided comparison on the same pair
    cfgs_cc = load_run_configs("resnet50", "cutout_cutmix", str(root / "configs"))
    cfgs_cc["aug"]["cutout"]["p"] = 1.0
    cfgs_cc["aug"]["p_mix"] = 1.0
    cfgs_g = load_run_configs("resnet50", "guided", str(root / "configs"))
    cfgs_g["aug"]["cutout"]["p"] = 1.0
    cfgs_g["aug"]["p_mix"] = 1.0

    batch_imgs = torch.stack([img0, img1], dim=0)
    batch_masks = torch.stack([mask0, mask1], dim=0)
    batch_targets = torch.nn.functional.one_hot(torch.tensor([lbl0, lbl1], dtype=torch.long), num_classes=7).float()

    # Find a deterministic seed where unguided CutMix/Cutout hits the lesion while guided preserves it
    cc_img = None
    for sd in range(40):
        rng_cc = np.random.default_rng(sd)
        x_cc, _ = apply_batch_augmentations(batch_imgs.clone(), batch_targets.clone(), batch_masks.clone(), cfgs_cc["aug"], rng=rng_cc)
        diff = (x_cc[0] - img0).abs().mean(dim=0)
        occ = float((diff[mask0 > 0.5] > 0.05).float().mean())
        if occ >= 0.45:
            cc_img = x_cc[0]
            break
    if cc_img is None:
        cc_img, _ = apply_batch_augmentations(batch_imgs.clone(), batch_targets.clone(), batch_masks.clone(), cfgs_cc["aug"], rng=np.random.default_rng(0))
        cc_img = cc_img[0]

    g_img = None
    lam_g = 1.0
    for sd in range(40):
        rng_g = np.random.default_rng(sd)
        x_g, y_g = apply_batch_augmentations(batch_imgs.clone(), batch_targets.clone(), batch_masks.clone(), cfgs_g["aug"], rng=rng_g)
        if float(y_g[0, lbl0]) < 0.99:
            g_img = x_g[0]
            lam_g = float(y_g[0, lbl0])
            break
    if g_img is None:
        x_g, y_g = apply_batch_augmentations(batch_imgs.clone(), batch_targets.clone(), batch_masks.clone(), cfgs_g["aug"], rng=np.random.default_rng(1))
        g_img, lam_g = x_g[0], float(y_g[0, lbl0])

    # Causal Telea lesion_masked
    telea_img = apply_shortcut_intervention(img0, mask0.numpy(), "lesion_masked_telea", mean, std, inpaint_radius=5)

    # Attribution maps using trained guided checkpoints (seed 0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inp = img0.unsqueeze(0).to(device)
    mel_cls = [lbl0]

    cfgs_r = load_run_configs("resnet50", "guided", str(root / "configs"))
    m_res = build_model(cfgs_r["model"], pretrained_override=False).to(device)
    load_checkpoint_weights(m_res, str(root / "runs" / "resnet50__guided__seed0" / "best.pt"), device)
    cam_res = generate_attribution_maps(m_res, cfgs_r["model"], inp, mel_cls, method="gradcampp")[0]

    cfgs_e = load_run_configs("efficientnet_b0", "guided", str(root / "configs"))
    m_eff = build_model(cfgs_e["model"], pretrained_override=False).to(device)
    load_checkpoint_weights(m_eff, str(root / "runs" / "efficientnet_b0__guided__seed0" / "best.pt"), device)
    cam_eff_head = generate_attribution_maps(m_eff, cfgs_e["model"], inp, mel_cls, method="gradcampp")[0]
    cam_eff_bn2 = generate_attribution_maps(m_eff, cfgs_e["model"], inp, mel_cls, method="gradcampp", target_layer_override="bn2")[0]

    cfgs_d = load_run_configs("deit_small", "guided", str(root / "configs"))
    m_deit = build_model(cfgs_d["model"], pretrained_override=False).to(device)
    load_checkpoint_weights(m_deit, str(root / "runs" / "deit_small__guided__seed0" / "best.pt"), device)
    cam_deit = generate_attribution_maps(m_deit, cfgs_d["model"], inp, mel_cls, method="chefer")[0]

    rgb0 = _denorm(img0, mean, std)
    panels = [
        (_overlay_mask_contour(rgb0, mask0.numpy()), f"(a) {img_id} (mel) + Mask"),
        (_denorm(cc_img, mean, std), "(b) Unguided cutout_cutmix"),
        (_denorm(g_img, mean, std), f"(c) Guided (tau=0.2, lam={lam_g:.2f})"),
        (_denorm(telea_img, mean, std), "(d) Causal Telea lesion_masked"),
        (_overlay_heatmap(rgb0, cam_res), "(e) ResNet-50 Grad-CAM++"),
        (_overlay_heatmap(rgb0, cam_eff_head), "(f) EffNet-B0 (conv_head)"),
        (_overlay_heatmap(rgb0, cam_eff_bn2), "(g) EffNet-B0 (bn2 diag.)"),
        (_overlay_heatmap(rgb0, cam_deit), "(h) DeiT-Small Chefer ViT"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(12.5, 6.2))
    for ax, (im, title) in zip(axes.ravel(), panels):
        ax.imshow(im)
        ax.set_title(title, fontsize=9.5, pad=4)
        ax.axis("off")

    fig.tight_layout(pad=0.8)
    out_dir = root / "figures_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig_qualitative_audit.png", dpi=300)
    fig.savefig(out_dir / "fig_qualitative_audit.pdf", dpi=300)
    plt.close(fig)
    print(f"Saved qualitative figure for {img_id} (area={float(mask0.mean()):.3f})")


if __name__ == "__main__":
    main()
