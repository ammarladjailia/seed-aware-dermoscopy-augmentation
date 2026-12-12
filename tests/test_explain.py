"""Mandatory Milestone 6 tests: alignment, deletion/insertion bounds, and shortcuts."""

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.explain.alignment import compute_alignment_metrics, compute_energy_in_mask
from src.explain.attribution import generate_attribution_maps
from src.explain.baselines import (
    compute_energy_lift,
    fit_central_prior_sigmas,
    make_central_prior_map,
    make_random_smoothed_map,
    make_sobel_edge_map,
)
from src.explain.fidelity import compute_deletion_insertion
from src.explain.sanity import (
    compute_hog_cosine_sim,
    compute_ssim_map,
    run_cascading_sanity_check,
    run_independent_sanity_check,
)
from src.explain.shortcuts import apply_shortcut_intervention, make_random_same_area_mask


class _DummyNet(nn.Module):
    def __init__(self, num_classes: int = 7) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.pool(self.conv(x)).flatten(1))


def test_alignment_exact_and_uniform_maps() -> None:
    """Verify energy_in_mask == 1 for mask-identical saliency and == area ratio for uniform map."""
    mask = np.zeros((224, 224), dtype=np.float32)
    mask[50:150, 50:150] = 1.0  # area = 10000 / 50176

    e_exact = compute_energy_in_mask(mask, mask)
    assert e_exact == pytest.approx(1.0, abs=1e-6)

    uniform = np.ones((224, 224), dtype=np.float32)
    expected_ratio = float(mask.sum()) / float(mask.size)
    e_uniform = compute_energy_in_mask(uniform, mask)
    assert e_uniform == pytest.approx(expected_ratio, abs=1e-5)

    m = compute_alignment_metrics(mask, mask)
    assert m["iou_thresh"] == pytest.approx(1.0, abs=1e-6)
    assert m["iou_topk"] == pytest.approx(1.0, abs=1e-6)
    assert m["pointing_game"] == 1.0


def test_deletion_insertion_auc_bounds() -> None:
    """Verify deletion and insertion AUCs lie in [0, 1]."""
    model = _DummyNet()
    img = torch.rand((3, 224, 224))
    sal = np.random.default_rng(0).random((224, 224)).astype(np.float32)
    res = compute_deletion_insertion(
        model, img, sal, target_class=0, device=torch.device("cpu"), steps=10
    )
    assert 0.0 <= float(res["deletion_auc"]) <= 1.0
    assert 0.0 <= float(res["insertion_auc"]) <= 1.0


def test_shortcut_interventions_shape_and_effect() -> None:
    """Verify lesion_masked and background_only preserve tensor shape and modify lesion region."""
    img = torch.randn((3, 224, 224))
    mask = np.zeros((224, 224), dtype=np.uint8)
    mask[80:140, 80:140] = 1
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    bg_only = apply_shortcut_intervention(img, mask, "background_only", mean, std)
    assert bg_only.shape == img.shape
    assert torch.allclose(bg_only[:, 80:140, 80:140], torch.zeros((3, 60, 60)))

    lesion_masked = apply_shortcut_intervention(img, mask, "lesion_masked", mean, std)
    assert lesion_masked.shape == img.shape
    assert not torch.allclose(lesion_masked[:, 80:140, 80:140], img[:, 80:140, 80:140])


def test_cascading_sanity_check_device_generator() -> None:
    """Verify cascading sanity check runs cleanly on CPU and CUDA without generator mismatch."""
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    model_cfg = {"arch_family": "cnn", "target_layer": "conv"}
    imgs = torch.randn((2, 3, 32, 32))
    for dev in devices:
        model = _DummyNet().to(dev)
        res = run_cascading_sanity_check(
            model=model,
            model_cfg=model_cfg,
            images=imgs,
            target_classes=[0, 1],
            method="gradcampp",
            fractions=[0.0, 0.5, 1.0],
            device=dev,
            image_size=32,
            seed=0,
        )
        assert res["frac_0.00"] == pytest.approx(1.0, abs=1e-6)
        assert set(res.keys()) == {"frac_0.00", "frac_0.50", "frac_1.00"}


def test_generate_attribution_maps_chunked_scorecam() -> None:
    """Verify chunked ScoreCAM and GradCAM++ produce valid (B, H, W) maps for multi-image batches."""
    model_cfg = {"arch_family": "cnn", "target_layer": "conv"}
    model = _DummyNet()
    imgs = torch.randn((3, 3, 32, 32))
    for method in ("scorecam", "gradcampp", "layercam"):
        maps = generate_attribution_maps(
            model=model,
            model_cfg=model_cfg,
            images=imgs,
            target_classes=[0, 1, 2],
            method=method,
            image_size=32,
        )
        assert maps.shape == (3, 32, 32)
        assert np.all(maps >= 0.0) and np.all(maps <= 1.0)


def test_baselines_lift_and_sobel() -> None:
    """Verify XAI reference baselines and area-normalized energy lift."""
    mask = np.zeros((64, 64), dtype=np.float32)
    mask[16:48, 16:48] = 1.0  # area ratio = 0.25
    sy, sx = fit_central_prior_sigmas([mask], image_size=64)
    assert sy > 0.0 and sx > 0.0
    cp = make_central_prior_map(image_size=64, sigma_y=sy, sigma_x=sx)
    rm = make_random_smoothed_map(image_size=64, sigma=4.0, seed=0)
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    rgb[16:48, 16:48] = 200
    sm = make_sobel_edge_map(rgb, image_size=64)
    for m in (cp, rm, sm):
        assert m.shape == (64, 64)
        assert np.all(m >= 0.0) and np.all(m <= 1.0)
    assert compute_energy_lift(0.5, mask) == pytest.approx(2.0, abs=1e-6)


def test_chefer_vit_class_discriminative() -> None:
    """Verify Chefer Transformer attribution produces valid class-dependent maps."""
    import timm

    model = timm.create_model("deit_small_patch16_224", pretrained=False, num_classes=7)
    model.eval()
    img = torch.randn((1, 3, 224, 224))
    cfg = {"arch_family": "vit", "target_layer": "blocks[-1].norm1"}
    m0 = generate_attribution_maps(model, cfg, img, [0], method="chefer", image_size=224)[0]
    m1 = generate_attribution_maps(model, cfg, img, [1], method="chefer", image_size=224)[0]
    assert m0.shape == (224, 224)
    assert np.all(m0 >= 0.0) and np.all(m0 <= 1.0)
    assert not np.allclose(m0, m1)


def test_sanity_extended_and_shortcut_controls() -> None:
    """Verify SSIM/HOG sanity variants and extended shortcut controls."""
    model = _DummyNet()
    cfg = {"arch_family": "cnn", "target_layer": "conv"}
    imgs = torch.randn((2, 3, 32, 32))
    res = run_cascading_sanity_check(
        model, cfg, imgs, [0, 1], method="gradcam", fractions=[0.0, 1.0],
        device=torch.device("cpu"), image_size=32, randomize_bn=True, return_all_metrics=True,
    )
    assert res["frac_0.00"]["ssim"] == pytest.approx(1.0, abs=1e-6)
    indep = run_independent_sanity_check(
        model, cfg, imgs, [0, 1], method="gradcam", device=torch.device("cpu"), image_size=32, n_bands=2
    )
    assert len(indep) == 2
    assert compute_ssim_map(np.ones((32, 32)), np.ones((32, 32))) == pytest.approx(1.0, abs=1e-6)
    assert 0.0 <= compute_hog_cosine_sim(np.random.rand(32, 32), np.random.rand(32, 32)) <= 1.0

    img = torch.randn((3, 64, 64))
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[20:40, 20:40] = 1
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    for mode in ("lesion_masked_blur", "lesion_masked_noise", "lesion_masked_mean", "background_only_dilated10"):
        out = apply_shortcut_intervention(img, mask, mode, mean, std)
        assert out.shape == img.shape
    rmask = make_random_same_area_mask(mask, np.random.default_rng(0))
    assert rmask.sum() == mask.sum()
