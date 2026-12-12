"""Mandatory Milestone 3 & 4 tests: mixing operators, label sums, and guided bounds."""

import numpy as np
import pytest
import torch

from src.augment.compose import apply_batch_augmentations
from src.augment.cutmix import apply_cutmix, sample_cutmix_bbox
from src.augment.guided import apply_guided_cutmix, apply_guided_cutout, perturb_masks
from src.augment.mixup import apply_mixup
from src.augment.saliencymix import apply_saliencymix
from src.utils.config import load_yaml


def _make_dummy_batch(batch_size: int = 16, size: int = 224, num_classes: int = 7):
    images = torch.rand((batch_size, 3, size, size))
    labels = torch.arange(batch_size) % num_classes
    targets = torch.zeros((batch_size, num_classes))
    targets[torch.arange(batch_size), labels] = 1.0
    masks = torch.zeros((batch_size, size, size))
    # Central lesion disk/square (~20% of image area)
    masks[:, 60:160, 60:160] = 1.0
    return images, targets, masks


def test_cutmix_lambda_area_adjustment() -> None:
    """Verify CutMix lambda is adjusted to the exact clipped box area."""
    rng = np.random.default_rng(42)
    for _ in range(100):
        y1, x1, y2, x2, lam_adj = sample_cutmix_bbox(224, 224, lam=0.5, rng=rng)
        expected = 1.0 - ((y2 - y1) * (x2 - x1)) / float(224 * 224)
        assert lam_adj == pytest.approx(expected, abs=1e-7)
        assert 0.0 <= lam_adj <= 1.0


def test_mixed_labels_sum_to_one_across_all_configs() -> None:
    """Verify soft labels sum to 1 and remain in [0, 1] for all aug configs."""
    aug_names = [
        "none",
        "classic",
        "randaug",
        "trivialaug",
        "cutout",
        "cutmix",
        "mixup",
        "cutout_cutmix",
        "cutout_mixup",
        "cutmix_mixup",
        "triple",
        "guided",
        "guided_mixup_bg",
        "saliencymix",
    ]
    rng = np.random.default_rng(0)
    for name in aug_names:
        cfg = load_yaml(f"configs/aug/{name}.yaml")
        cfg_force = dict(cfg)
        if "p_mix" in cfg_force and cfg_force["p_mix"] > 0:
            cfg_force["p_mix"] = 1.0
        images, targets, masks = _make_dummy_batch()
        _, out_targets = apply_batch_augmentations(images, targets, masks, cfg_force, rng)
        sums = out_targets.sum(dim=1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5), f"Failed sum for {name}"
        assert (out_targets >= -1e-6).all() and (out_targets <= 1.0 + 1e-6).all()


def test_guided_cutout_lesion_overlap_bound_500_draws() -> None:
    """Verify guided Cutout covers <= tau of lesion in >= 95% of 500 draws."""
    cfg = load_yaml("configs/aug/guided.yaml")
    cfg["cutout"]["p"] = 1.0
    tau = float(cfg["guided"]["tau"])
    rng = np.random.default_rng(123)

    images, _, masks = _make_dummy_batch(batch_size=500, size=224)
    _, erased = apply_guided_cutout(images, masks, cfg, rng)

    lesion_areas = masks.sum(dim=(1, 2))
    overlap_ratios = ((erased * masks).sum(dim=(1, 2)) / lesion_areas).numpy()
    ok_fraction = float((overlap_ratios <= tau + 1e-6).mean())
    assert ok_fraction >= 0.95


def test_guided_cutmix_lesion_overlap_and_targets() -> None:
    """Verify guided CutMix respects overlap <= tau and produces valid soft targets."""
    cfg = load_yaml("configs/aug/guided.yaml")
    tau = float(cfg["guided"]["tau"])
    rng = np.random.default_rng(7)
    images, targets, masks = _make_dummy_batch(batch_size=64, size=224)

    out_imgs, out_targets = apply_guided_cutmix(images, targets, masks, cfg, rng)
    assert out_imgs.shape == images.shape
    assert torch.allclose(out_targets.sum(dim=1), torch.ones(64), atol=1e-5)

    # Check pixels inside lesion M_i that changed from images[i] are <= tau (ignoring identical values)
    changed = (out_imgs - images).abs().sum(dim=1) > 1e-6
    covered_frac = (changed.float() * masks).sum(dim=(1, 2)) / masks.sum(dim=(1, 2))
    assert float((covered_frac <= tau + 1e-6).float().mean()) >= 0.95


def test_guided_stats_2x2_and_saliencymix() -> None:
    """Verify T4.1 stats tracking, T4.3 2x2 flags, T4.5 mask perturbation, and T4.6 SaliencyMix."""
    cfg = load_yaml("configs/aug/guided.yaml")
    cfg["p_mix"] = 1.0
    rng = np.random.default_rng(11)
    images, targets, masks = _make_dummy_batch(batch_size=16, size=224)

    stats: dict = {}
    out_i, out_t = apply_batch_augmentations(images, targets, masks, cfg, rng, stats_out=stats)
    assert out_i.shape == images.shape
    assert torch.allclose(out_t.sum(dim=1), torch.ones(16), atol=1e-5)
    assert stats["cutmix_attempted"] == 16.0
    assert stats["cutmix_accepted"] + stats["cutmix_fallback"] == 16.0

    # T4.3: (rejection=True, use_lesion_target=False) and (rejection=False, use_lesion_target=True)
    _, t_rej_only = apply_guided_cutmix(images, targets, masks, cfg, rng, rejection=True, use_lesion_target=False)
    _, t_tgt_only = apply_guided_cutmix(images, targets, masks, cfg, rng, rejection=False, use_lesion_target=True)
    assert torch.allclose(t_rej_only.sum(dim=1), torch.ones(16), atol=1e-5)
    assert torch.allclose(t_tgt_only.sum(dim=1), torch.ones(16), atol=1e-5)

    # T4.5: mask perturbations
    dil = perturb_masks(masks, "dilate_k5")
    ero = perturb_masks(masks, "erode_k5")
    otsu = perturb_masks(masks, "auto_otsu", images=images)
    assert float(dil.sum()) >= float(masks.sum()) >= float(ero.sum())
    assert otsu.shape == masks.shape

    # T4.6: SaliencyMix
    sm_cfg = load_yaml("configs/aug/saliencymix.yaml")
    sm_imgs, sm_tgts = apply_saliencymix(images, targets, sm_cfg, rng)
    assert sm_imgs.shape == images.shape
    assert torch.allclose(sm_tgts.sum(dim=1), torch.ones(16), atol=1e-5)


def test_patch_pool_matched_cutout_and_cutmix(tmp_path) -> None:
    """Verify empirical patch-pool matching constrains Cutout sides and CutMix box areas."""
    pool_file = tmp_path / "pool.npz"
    np.savez(
        pool_file,
        cutout_sides=np.array([32, 32, 48], dtype=np.int32),
        cutmix_hw=np.array([[40, 50], [40, 50]], dtype=np.int32),
    )
    cfg = load_yaml("configs/aug/cutout_cutmix.yaml")
    cfg["cutout"]["p"] = 1.0
    cfg["cutout"]["patch_pool_path"] = str(pool_file)
    cfg["cutmix"]["patch_pool_path"] = str(pool_file)
    cfg["p_mix"] = 1.0

    images, targets, masks = _make_dummy_batch(batch_size=8, size=224, num_classes=8)
    rng = np.random.default_rng(99)
    out_imgs, out_tgts = apply_batch_augmentations(images, targets, masks, cfg, rng)
    assert out_imgs.shape == images.shape
    assert torch.allclose(out_tgts.sum(dim=1), torch.ones(8), atol=1e-5)
    expected_lam = 1.0 - (40.0 * 50.0) / float(224 * 224)
    # Every non-fixed-point partner mix must have max soft-label probability equal to expected_lam
    max_vals = out_tgts.max(dim=1).values
    assert ((max_vals - expected_lam).abs() < 1e-5).sum() >= 6


def test_guided_cutmix_partner_lesion_source() -> None:
    """Lesion-paste CutMix: host occlusion stays <= tau, the pasted box carries the partner lesion,
    so lambda_lesion < 1 for every accepted mix, and targets remain valid."""
    cfg = load_yaml("configs/aug/guided_lesionpaste.yaml")
    assert cfg["cutmix"]["source"] == "partner_lesion"
    tau = float(cfg["guided"]["tau"])
    rng = np.random.default_rng(3)
    images, targets, masks = _make_dummy_batch(batch_size=32, size=224)
    stats = {}
    out_imgs, out_targets = apply_guided_cutmix(images, targets, masks, cfg, rng, stats_out=stats)
    assert torch.allclose(out_targets.sum(dim=1), torch.ones(32), atol=1e-5)
    changed = (out_imgs - images).abs().sum(dim=1) > 1e-6
    covered_frac = (changed.float() * masks).sum(dim=(1, 2)) / masks.sum(dim=(1, 2))
    assert float((covered_frac <= tau + 1e-6).float().mean()) >= 0.95
    accepted = stats.get("cutmix_accepted", 0.0)
    assert accepted > 0
    assert stats.get("cutmix_partner_lesion_pasted", 0.0) == accepted
    # Every accepted mix pastes partner lesion pixels, so no accepted mix keeps a hard label.
    assert stats.get("cutmix_lam_eq_1", 0.0) == stats.get("cutmix_fallback", 0.0)
