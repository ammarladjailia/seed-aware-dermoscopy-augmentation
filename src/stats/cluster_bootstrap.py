"""Vectorized hierarchical paired cluster bootstrap for classification and calibration metrics."""

from typing import Dict, List, Tuple
import numpy as np


def generate_cluster_weights(
    cluster_ids: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Generate shared bootstrap cluster count matrix W of shape (n_boot, n_clusters)."""
    _, inv = np.unique(cluster_ids.astype(str), return_inverse=True)
    n_clusters = int(inv.max()) + 1 if len(inv) > 0 else 0
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    weights = np.zeros((n_boot, n_clusters), dtype=np.float64)
    for b in range(n_boot):
        weights[b] = np.bincount(sampled[b], minlength=n_clusters)
    return weights, inv.astype(np.int64), n_clusters


def _metrics_from_confusion_batch(
    cm: np.ndarray,
    class_names: List[str],
) -> Dict[str, np.ndarray]:
    """Compute accuracy, balanced_accuracy, macro_f1, and per-class F1/recall for (B, C, C)."""
    c = len(class_names)
    total = cm.sum(axis=(1, 2)).clip(min=1e-12)
    tp = np.diagonal(cm, axis1=1, axis2=2)  # (B, C)
    support = cm.sum(axis=2)  # (B, C) true counts
    pred_cnt = cm.sum(axis=1)  # (B, C) predicted counts

    acc = tp.sum(axis=1) / total

    with np.errstate(divide="ignore", invalid="ignore"):
        recall = np.where(support > 0, tp / np.maximum(support, 1e-12), 0.0)
        precision = np.where(pred_cnt > 0, tp / np.maximum(pred_cnt, 1e-12), 0.0)
        denom = precision + recall
        f1 = np.where(denom > 0, 2.0 * precision * recall / np.maximum(denom, 1e-12), 0.0)

    # Balanced accuracy: mean over classes with support > 0 (matches sklearn balanced_accuracy_score)
    valid_cls = support > 0
    bal_acc = np.where(
        valid_cls.sum(axis=1) > 0,
        (recall * valid_cls).sum(axis=1) / np.maximum(valid_cls.sum(axis=1), 1),
        0.0,
    )
    # Macro-F1 across all C classes (matches sklearn f1_score(..., average="macro", zero_division=0))
    macro_f1 = f1.mean(axis=1)

    out: Dict[str, np.ndarray] = {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
    }
    for idx, cname in enumerate(class_names):
        out[f"{cname}_recall"] = recall[:, idx]
        out[f"{cname}_f1"] = f1[:, idx]
    if "mel" in class_names:
        mel_idx = class_names.index("mel")
        out["mel_recall"] = recall[:, mel_idx]
    return out


def _weighted_roc_auc_batch(
    y_bin: np.ndarray,
    scores: np.ndarray,
    img_weights: np.ndarray,
) -> np.ndarray:
    """Compute exact weighted ROC-AUC for (B, N) sample weights handling score ties."""
    order = np.argsort(-scores, kind="mergesort")
    y_s = y_bin[order]
    s_s = scores[order]
    is_end = np.r_[s_s[:-1] != s_s[1:], True]

    w_s = img_weights[:, order]  # (B, N)
    tp_cum = np.cumsum(w_s * y_s[None, :], axis=1)[:, is_end]
    fp_cum = np.cumsum(w_s * (1.0 - y_s[None, :]), axis=1)[:, is_end]

    pos_tot = tp_cum[:, -1:]
    neg_tot = fp_cum[:, -1:]
    valid = (pos_tot[:, 0] > 0) & (neg_tot[:, 0] > 0)

    b = img_weights.shape[0]
    auc = np.full(b, np.nan, dtype=np.float64)
    if not np.any(valid):
        return auc

    tpr = np.concatenate([np.zeros((b, 1)), tp_cum / np.maximum(pos_tot, 1e-12)], axis=1)
    fpr = np.concatenate([np.zeros((b, 1)), fp_cum / np.maximum(neg_tot, 1e-12)], axis=1)
    area = 0.5 * ((fpr[:, 1:] - fpr[:, :-1]) * (tpr[:, 1:] + tpr[:, :-1])).sum(axis=1)
    auc[valid] = area[valid]
    return auc


def compute_bootstrap_metrics_for_run(
    probs: np.ndarray,
    labels: np.ndarray,
    img_cluster_idx: np.ndarray,
    cluster_weights: np.ndarray,
    class_names: List[str],
    ece_bins: int = 15,
    include_auc: bool = True,
) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """Compute point estimates and (n_boot,) cluster-bootstrap distributions for one run."""
    n_boot, n_clusters = cluster_weights.shape
    num_classes = len(class_names)
    preds = probs.argmax(axis=1)

    # 1. Per-cluster flattened confusion matrix (n_clusters, C*C)
    cm_cluster = np.zeros((n_clusters, num_classes * num_classes), dtype=np.float64)
    flat_idx = labels * num_classes + preds
    np.add.at(cm_cluster, (img_cluster_idx, flat_idx), 1.0)

    cm_point = cm_cluster.sum(axis=0).reshape(1, num_classes, num_classes)
    cm_boot = (cluster_weights @ cm_cluster).reshape(n_boot, num_classes, num_classes)

    point_cls = _metrics_from_confusion_batch(cm_point, class_names)
    boot_cls = _metrics_from_confusion_batch(cm_boot, class_names)

    # 2. Per-cluster 15-bin ECE statistics & Brier
    confs = probs.max(axis=1).astype(np.float64)
    accs = (preds == labels).astype(np.float64)
    bin_edges = np.linspace(0.0, 1.0, ece_bins + 1)
    # Match src/eval/calibration.py: bin 0 includes [0, edge1], others (low, high]
    bin_idx = np.empty(len(labels), dtype=np.int64)
    for b_i in range(ece_bins):
        low, high = bin_edges[b_i], bin_edges[b_i + 1]
        if b_i == 0:
            m = (confs >= low) & (confs <= high)
        else:
            m = (confs > low) & (confs <= high)
        bin_idx[m] = b_i

    c_cnt = np.zeros((n_clusters, ece_bins), dtype=np.float64)
    c_acc = np.zeros((n_clusters, ece_bins), dtype=np.float64)
    c_conf = np.zeros((n_clusters, ece_bins), dtype=np.float64)
    np.add.at(c_cnt, (img_cluster_idx, bin_idx), 1.0)
    np.add.at(c_acc, (img_cluster_idx, bin_idx), accs)
    np.add.at(c_conf, (img_cluster_idx, bin_idx), confs)

    def _ece_from_agg(cnt: np.ndarray, acc_s: np.ndarray, conf_s: np.ndarray) -> np.ndarray:
        n_tot = cnt.sum(axis=1, keepdims=True).clip(min=1e-12)
        with np.errstate(divide="ignore", invalid="ignore"):
            diff = np.where(cnt > 0, np.abs(acc_s - conf_s), 0.0)
        return (diff.sum(axis=1) / n_tot[:, 0])

    ece_point = float(_ece_from_agg(c_cnt.sum(axis=0, keepdims=True), c_acc.sum(axis=0, keepdims=True), c_conf.sum(axis=0, keepdims=True))[0])
    ece_boot = _ece_from_agg(cluster_weights @ c_cnt, cluster_weights @ c_acc, cluster_weights @ c_conf)

    one_hot = np.zeros((len(labels), num_classes), dtype=np.float64)
    one_hot[np.arange(len(labels)), labels] = 1.0
    brier_per_img = np.sum((probs.astype(np.float64) - one_hot) ** 2, axis=1)
    c_brier = np.bincount(img_cluster_idx, weights=brier_per_img, minlength=n_clusters)
    c_n = np.bincount(img_cluster_idx, minlength=n_clusters).astype(np.float64)
    brier_point = float(c_brier.sum() / max(c_n.sum(), 1e-12))
    brier_boot = (cluster_weights @ c_brier) / np.maximum(cluster_weights @ c_n, 1e-12)

    point_out: Dict[str, float] = {k: float(v[0]) for k, v in point_cls.items()}
    boot_out: Dict[str, np.ndarray] = dict(boot_cls)
    point_out["ece"] = ece_point
    boot_out["ece"] = ece_boot
    point_out["brier"] = brier_point
    boot_out["brier"] = brier_boot

    # 3. Macro-AUC (chunked over bootstrap replicates to limit memory)
    if include_auc:
        aucs_point = []
        aucs_boot = np.empty((num_classes, n_boot), dtype=np.float64)
        ones_w = np.ones((1, len(labels)), dtype=np.float64)
        chunk = 250
        for cls_i in range(num_classes):
            y_bin = (labels == cls_i).astype(np.float64)
            sc = probs[:, cls_i].astype(np.float64)
            aucs_point.append(float(_weighted_roc_auc_batch(y_bin, sc, ones_w)[0]))
            for start in range(0, n_boot, chunk):
                end = min(start + chunk, n_boot)
                img_w = cluster_weights[start:end, img_cluster_idx]
                aucs_boot[cls_i, start:end] = _weighted_roc_auc_batch(y_bin, sc, img_w)
        point_out["macro_auc"] = float(np.nanmean(aucs_point))
        boot_out["macro_auc"] = np.nanmean(aucs_boot, axis=0)
        if "mel" in class_names:
            mel_idx = class_names.index("mel")
            point_out["mel_auc"] = aucs_point[mel_idx]
            boot_out["mel_auc"] = aucs_boot[mel_idx]

    return point_out, boot_out


def summarize_paired_bootstrap(
    point_a: float,
    point_b: float,
    boot_a: np.ndarray,
    boot_b: np.ndarray,
) -> Dict[str, float]:
    """Summarize paired difference (A - B) with 95% bootstrap CI and two-sided p-value."""
    delta = float(point_a - point_b)
    diffs = boot_a - boot_b
    valid = diffs[~np.isnan(diffs)]
    n = len(valid)
    if n == 0:
        return {
            "delta": delta,
            "IC95_low": float("nan"),
            "IC95_high": float("nan"),
            "p_brut": 1.0,
            "boot_mean_diff": float("nan"),
            "boot_se": float("nan"),
        }
    ci_low, ci_high = np.quantile(valid, [0.025, 0.975])
    p_le = (float(np.sum(valid <= 0.0)) + 1.0) / (n + 1.0)
    p_ge = (float(np.sum(valid >= 0.0)) + 1.0) / (n + 1.0)
    p_brut = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "delta": delta,
        "IC95_low": float(ci_low),
        "IC95_high": float(ci_high),
        "p_brut": float(p_brut),
        "boot_mean_diff": float(np.mean(valid)),
        "boot_se": float(np.std(valid, ddof=1)) if n > 1 else 0.0,
    }


def summarize_paired_bootstrap_across_seeds(
    pt_a_list: List[Dict[str, float]],
    bt_a_list: List[Dict[str, np.ndarray]],
    pt_b_list: List[Dict[str, float]],
    bt_b_list: List[Dict[str, np.ndarray]],
    metric: str,
) -> Dict[str, float]:
    """Aggregate point and bootstrap distributions across seeds and summarize paired difference (A - B)."""
    pt_a = float(np.mean([p[metric] for p in pt_a_list]))
    pt_b = float(np.mean([p[metric] for p in pt_b_list]))
    bt_a = np.mean(np.stack([b[metric] for b in bt_a_list], axis=0), axis=0)
    bt_b = np.mean(np.stack([b[metric] for b in bt_b_list], axis=0), axis=0)
    return summarize_paired_bootstrap(pt_a, pt_b, bt_a, bt_b)


def generate_seed_indices(
    n_seeds: int,
    n_boot: int,
    seed: int = 0,
) -> np.ndarray:
    """Draw (n_boot, n_seeds) seed indices with replacement for the outer bootstrap level."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_seeds, size=(n_boot, n_seeds))


def summarize_hierarchical_bootstrap(
    pt_a_list: List[Dict[str, float]],
    bt_a_list: List[Dict[str, np.ndarray]],
    pt_b_list: List[Dict[str, float]],
    bt_b_list: List[Dict[str, np.ndarray]],
    metric: str,
    seed_idx_a: np.ndarray,
    seed_idx_b: np.ndarray = None,
) -> Dict[str, float]:
    """Two-level (seed x lesion-cluster) bootstrap of the mean difference A - B.

    Outer level: training seeds are resampled with replacement (``seed_idx_a``, shape
    (n_boot, n_seeds)). Passing the same indices for B (``seed_idx_b=None``) gives the
    paired-by-seed design; independent indices give the unpaired design.
    Inner level: lesion clusters are resampled via the shared cluster weights already
    used to build each run's bootstrap distribution (replicate b uses the same cluster
    draw for every run), so both training and test-sampling variability enter the CI.
    """
    if seed_idx_b is None:
        seed_idx_b = seed_idx_a
    pts_a = np.array([p[metric] for p in pt_a_list], dtype=np.float64)
    pts_b = np.array([p[metric] for p in pt_b_list], dtype=np.float64)
    boot_a = np.stack([b[metric] for b in bt_a_list], axis=1)  # (n_boot, n_seeds)
    boot_b = np.stack([b[metric] for b in bt_b_list], axis=1)
    n_boot = boot_a.shape[0]
    if seed_idx_a.shape[0] != n_boot or seed_idx_b.shape[0] != n_boot:
        raise ValueError("seed index matrices must have n_boot rows matching the run bootstraps")
    if seed_idx_a.max() >= boot_a.shape[1] or seed_idx_b.max() >= boot_b.shape[1]:
        raise ValueError("seed indices exceed the number of available seeds")
    hier_a = np.take_along_axis(boot_a, seed_idx_a, axis=1).mean(axis=1)
    hier_b = np.take_along_axis(boot_b, seed_idx_b, axis=1).mean(axis=1)
    return summarize_paired_bootstrap(float(pts_a.mean()), float(pts_b.mean()), hier_a, hier_b)
