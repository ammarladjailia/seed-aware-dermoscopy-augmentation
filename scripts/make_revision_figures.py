"""Publication figures redrawn during the revision: ECE before/after Temperature Scaling per backbone,
and XAI energy lift per backbone (with the EfficientNet-B0 bn2 diagnostic shown separately).

Writes PDF and PNG (300 dpi) to figures_v2/ and copies the PDFs to Article_journal/figures/.
Colors: categorical slots 1-3 of the validated reference palette (blue, orange, aqua).
"""

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODELS = ["resnet50", "efficientnet_b0", "deit_small"]
MNAME = {"resnet50": "ResNet-50", "efficientnet_b0": "EfficientNet-B0", "deit_small": "DeiT-Small"}
AUGS = ["none", "classic", "randaug", "trivialaug", "cutout", "cutmix", "mixup",
        "cutout_cutmix", "cutout_mixup", "cutmix_mixup", "triple", "guided"]
METHOD = {"gradcam": "Grad-CAM", "gradcampp": "Grad-CAM++", "scorecam": "Score-CAM", "rollout": "Attention Rollout"}
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
TEXT2 = "#666666"

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "legend.frameon": False,
})


def _grid(ax) -> None:
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
    ax.set_axisbelow(True)


def _save(fig, stem: str, root: Path) -> None:
    out = root / "figures_v2"
    out.mkdir(exist_ok=True)
    fig.savefig(out / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    jdir = root / "Article_journal" / "figures"
    if jdir.exists():
        shutil.copy(out / f"{stem}.pdf", jdir / f"{stem}.pdf")


def fig_temperature_scaling(root: Path, height: float = 4.6, stem: str = "fig_temperature_scaling",
                            csv_path: Path = None, out_pdf: Path = None) -> None:
    """csv_path/out_pdf: optional override (e.g. 5-seed CSV written only to Article_CBM)."""
    ts = pd.read_csv(csv_path or root / "results_v2" / "phase4" / "temperature_scaling.csv")
    g = ts.groupby(["domain", "model", "aug"])[["ece_raw", "ece_ts"]].agg(["mean", "std"])
    doms = [("ham_test", "HAM10000 Test"), ("isic2019_dedup", "ISIC 2019 (dedup.)")]
    fig, axes = plt.subplots(2, 3, figsize=(7.16, height), sharey="row", sharex=True)
    x = np.arange(len(AUGS))
    w = 0.38
    for r, (dom, dlab) in enumerate(doms):
        for c, m in enumerate(MODELS):
            ax = axes[r, c]
            sub = g.loc[(dom, m)].reindex(AUGS)
            for off, key, col, lab in ((-w / 2, "ece_raw", C1, "Raw"), (w / 2, "ece_ts", C2, "After Temperature Scaling")):
                ax.bar(x + off, sub[(key, "mean")], width=w - 0.04, color=col, label=lab,
                       yerr=sub[(key, "std")], error_kw={"elinewidth": 0.6, "capsize": 1.2, "ecolor": "#555555"})
            n_seeds = int(ts[(ts["domain"] == dom) & (ts["model"] == m)]["seed"].nunique())
            if r == 0:
                ax.set_title(f"{MNAME[m]} ({n_seeds} seeds)")
            ax.set_xticks(x)
            ax.set_xticklabels(AUGS, rotation=55, ha="right", fontfamily="monospace", fontsize=6.5)
            _grid(ax)
            if c == 0:
                ax.set_ylabel(f"{dlab}\nECE (15 bins)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    if out_pdf is not None:
        fig.savefig(out_pdf, bbox_inches="tight")
        plt.close(fig)
        return
    _save(fig, stem, root)


def fig_xai_energy_lift(root: Path) -> None:
    lift = pd.read_csv(root / "results_v2" / "xai_with_lift_summary.csv")
    diag = pd.read_csv(root / "results_v2" / "xai_effnet_diagnostic.csv")
    bn2 = diag[(diag["layer"] == "bn2") & (diag["method"] == "gradcampp")].set_index("aug")["energy_lift"]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.9), sharey=True)
    x = np.arange(len(AUGS))
    w = 0.38
    for ax, m in zip(axes, MODELS):
        sub = lift[lift["model"] == m]
        methods = sorted(sub["method"].unique(), key=lambda k: list(METHOD).index(k))
        for i, (meth, col) in enumerate(zip(methods, (C1, C2))):
            s = sub[sub["method"] == meth].set_index("aug").reindex(AUGS)
            ax.bar(x + (i - 0.5) * w, s["energy_lift_mean"], width=w - 0.04, color=col, label=METHOD[meth],
                   yerr=s["energy_lift_std"], error_kw={"elinewidth": 0.6, "capsize": 1.2, "ecolor": "#555555"})
        if m == "efficientnet_b0":
            pts = bn2.reindex(AUGS)
            ax.plot(x, pts, linestyle="none", marker="D", markersize=4.5, color=C3,
                    markeredgecolor="white", markeredgewidth=0.8, label="Grad-CAM++ at bn2 (diagnostic)")
        ax.axhline(1.0, color=TEXT2, linestyle="--", linewidth=0.8, label="Uniform map (lift = 1)")
        layer = {"resnet50": " (layer4[-1])", "efficientnet_b0": " (conv_head)", "deit_small": ""}[m]
        ax.set_title(f"{MNAME[m]}{layer}")
        ax.set_xticks(x)
        ax.set_xticklabels(AUGS, rotation=55, ha="right", fontfamily="monospace", fontsize=6.5)
        _grid(ax)
        ax.legend(loc="upper left", ncol=1, fontsize=6.3, handlelength=1.4)
    axes[0].set_ylim(0, 6.4)
    axes[0].set_ylabel("Energy lift")
    fig.tight_layout()
    _save(fig, "fig_xai_energy_lift", root)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    fig_temperature_scaling(root)
    fig_temperature_scaling(root, height=3.6, stem="fig_temperature_scaling_compact")  # conference version
    fig_xai_energy_lift(root)
    print("Wrote fig_temperature_scaling(_compact) and fig_xai_energy_lift")


if __name__ == "__main__":
    main()
