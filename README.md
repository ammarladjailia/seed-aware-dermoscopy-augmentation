<div align="center">

# Does occlusion-avoiding lesion guidance improve dermoscopic classification?

### A seed-aware controlled evaluation

**Ammar Ladjailia · Aida Bouzid**<br>
Laboratory of Computer Science and Mathematics (LiM), University of Souk Ahras, Algeria

[![Paper](https://img.shields.io/badge/Paper-Computers%20in%20Biology%20and%20Medicine-1f6feb)](#citation)
[![Code DOI](https://img.shields.io/badge/Code%20DOI-10.5281%2Fzenodo.CODE__ID-0a7bbb)](https://doi.org/10.5281/zenodo.CODE_ID)
[![Data DOI](https://img.shields.io/badge/Data%20DOI-10.5281%2Fzenodo.25129807-0a7bbb)](https://doi.org/10.5281/zenodo.25129807)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](requirements.txt)
[![PyTorch 2.10](https://img.shields.io/badge/PyTorch-2.10-EE4C2C?logo=pytorch&logoColor=white)](requirements.txt)

</div>

---

Lesion-aware occlusion and mixing augmentations are increasingly proposed for dermoscopy, yet augmentation
comparisons rarely account for training stochasticity. This repository contains the complete code of a
controlled study of 12 augmentation policies on three backbones (ResNet-50, EfficientNet-B0, DeiT-Small)
with five seeds each (**180 models**), trained on lesion-grouped HAM10000 splits and tested externally on
near-duplicate-filtered ISIC 2019 (*n* = 14,648). It includes a segmentation-guided Cutout/CutMix operator
(`guided`), its mask-free controls, a two-level seed × lesion bootstrap, calibration and label-shift
diagnostics, and shortcut and attribution audits.

<p align="center">
  <img src="docs/figures/pipeline.png" width="92%" alt="Study workflow">
</p>

## Key findings

| | Finding |
|---|---|
| **Inference** | A lesion-only bootstrap declares 14 of 24 pre-specified effects significant; propagating seed variability leaves **2**. |
| **Guidance** | `guided` improves external Macro-F1 over `classic` on ResNet-50 (+0.030, 95% CI 0.013–0.047; replicated on five splits)… |
| **Mechanism** | …but a **mask-free** control that only matches its patch sizes reproduces the gain (+0.025, 95% CI 0.009–0.041). |
| **Calibration** | `guided` is less calibrated than unguided Cutout+CutMix; temperature scaling leaves external ECE at 0.123–0.228. |
| **Shortcuts** | Lesion-disjoint inpainting controls prevent overstating background sensitivity. |

<p align="center">
  <img src="docs/figures/forest_primary.png" width="62%" alt="Primary comparisons: lesion-only vs seed x lesion intervals">
  <br><em>The 24 primary comparisons: lesion-only intervals (grey) are too narrow once seed variability is ignored.</em>
</p>

## Contents

- [Installation](#installation)
- [Data](#data)
- [Quick start](#quick-start)
- [Reproducing the paper](#reproducing-the-paper)
- [Repository structure](#repository-structure)
- [Statistical protocol](#statistical-protocol)
- [Citation](#citation)
- [License and acknowledgements](#license-and-acknowledgements)

## Installation

```bash
git clone https://github.com/ammarladjailia/seed-aware-dermoscopy-augmentation.git
cd seed-aware-dermoscopy-augmentation
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make test            # 26 unit tests; the 3 that need the raw images are skipped until data/raw/ is filled
```

All experiments were run on a single NVIDIA RTX 4500 Ada (24 GB) with `bfloat16` and batch size 64 at
224 × 224. Every hyperparameter lives in `configs/`.

## Data

The images are **not redistributed**. Download HAM10000 (with its lesion segmentation masks) and the
ISIC 2019 training set from their original sources and place them as described in
[`data/README.md`](data/README.md).

This repository already contains the study's fixed assignments:

| File | Content |
|---|---|
| `data/splits/split_v1.csv` | Primary lesion-grouped 70/10/20 split of HAM10000 |
| `data/splits/split_rot{1..4}.csv` | Four rotations with disjoint test sets (five-split replication) |
| `output/isic2019_dedup_manifest.csv` | The 14,648 ISIC 2019 images of the external test set |
| `output/isic2019_removed_near_duplicates.csv` | The 237 near-duplicates removed, with the kept representative |
| `output/isic_near_duplicates_audit.csv` | All 1,311 hash-candidate pairs with pHash/dHash distances, MAE and correlation |

Cached test predictions, all statistical outputs and the results tables are archived on Zenodo
([10.5281/zenodo.25129807](https://doi.org/10.5281/zenodo.25129807)). Unzipping the three archives at the
root of this repository restores `results/`, `results_v2/` and the per-run predictions, so every
analysis below can be rerun **without retraining**.

## Quick start

```bash
make splits                                                       # lesion-grouped splits (already provided)
python scripts/dedup_isic2019.py --check                          # rebuild and verify the ISIC 2019 screening
python scripts/train.py --model resnet50 --aug guided --seed 0    # one training run
python scripts/evaluate.py --run runs/resnet50__guided__seed0 --split test --external isic2019
python scripts/explain.py  --run runs/resnet50__guided__seed0
```

Policies: `none`, `classic`, `randaug`, `trivialaug`, `cutout`, `cutmix`, `mixup`, `cutout_cutmix`,
`cutout_mixup`, `cutmix_mixup`, `triple`, `guided` (plus the controls `guided_lesionpaste`,
`guided_mixup_bg` and `saliencymix`). Backbones: `resnet50`, `efficientnet_b0`, `deit_small`.

## Reproducing the paper

<details open>
<summary><b>1. Train and cache predictions</b> (GPU)</summary>

```bash
python scripts/run_all.py --models resnet50 efficientnet_b0 deit_small --augs all --seeds 0 1 2 3 4
python scripts/cache_predictions.py          # per-image probabilities on HAM10000 Test and ISIC 2019 dedup
```
</details>

<details open>
<summary><b>2. Analyses</b> (CPU, from cached predictions)</summary>

| Manuscript | Script | Output |
|---|---|---|
| External screening (Suppl. S1) | `dedup_isic2019.py` | `output/isic2019_*.csv` |
| Fig. 2, Suppl. Tables S3–S6 | `run_phase3_stats.py` (intervals), `make_perclass_tables.py` (per-class F1) | `results_v2/tables/*_ci_n5.csv` |
| Fig. 4, Table 3 (24 primary tests) | `run_hierarchical_stats.py` | `results_v2/stats_tests_primary_n5_hierarchical.csv` |
| Table 4, Suppl. Table S7 (five splits) | `run_phase3_multisplit.py` | `results_v2/splits/` |
| Suppl. Tables S8–S9 (AUROC) | `run_auroc_stats.py` | `results_v2/auroc/` |
| Table 5, Suppl. Tables S10–S12 (mechanism, ablations) | `run_phase4_calibration.py --stages t41`, `run_phase4_ablation.py`, `run_revision_stats.py`, `run_hierarchical_exploratory.py` | `results_v2/phase4/` |
| Fig. 5, Suppl. Table S13 (calibration) | `run_phase4_calibration.py --stages t47`, `run_calibration_seeds34.py` | `results_v2/phase6/temperature_scaling_all_seeds.csv` |
| Table 6 (label shift) | `run_label_shift_diagnostic.py --all-seeds` | `results_v2/label_shift_5seeds/` |
| Table 7, Suppl. Tables S14–S15 (shortcuts) | `run_phase5_xai.py --stages t57` | `results_v2/shortcuts_controls.csv` |
| Suppl. Fig. S1, Tables S16–S18 (attribution) | `explain.py`, `run_phase5_xai.py` | `results_v2/xai_*.csv` |
| Fig. 3 (qualitative audit) | `make_qualitative_figure.py` | `figures_v2/` |

The `make_*_tables.py`, `make_cbm_assets.py` and `run_phase7_manuscript.py` scripts format these CSVs
into the LaTeX tables of the manuscript; they expect the manuscript sources, which are not part of this
repository.
</details>

<details>
<summary><b>3. Stage codes used by the scripts</b></summary>

| Script | `--stages` | Analysis |
|---|---|---|
| `run_phase3_multisplit.py` | – | Five-split replication (`split_v1` + 4 rotations, disjoint test sets) |
| `run_phase4_calibration.py` | `t41` / `t47` | Acceptance logging / temperature scaling |
| `run_phase4_ablation.py` | `t42` | Threshold sweep, τ ∈ {0.1, 0.2, 0.3, 0.4} |
| | `t43` | Rejection-only, target-only, probability-matched and patch-size-matched controls |
| | `t44`–`t46` | `guided_mixup_bg`, mask quality, SaliencyMix |
| | `t48`, `t49` | No early stopping, weighted loss |
| `run_phase5_xai.py` | `t51`–`t57` | Saliency baselines, LayerCAM and ViT relevance, sanity checks, correlations, shortcut interventions |
| `run_phase6_seeds.py` | `t61`–`t63` | Seeds 3–4 for EfficientNet-B0 and DeiT-Small |
</details>

## Repository structure

```
.
├── configs/        data, training, explanation, model and augmentation YAML files
├── data/           split assignments (images: see data/README.md)
├── docs/figures/   figures used in this README
├── output/         ISIC 2019 deduplication lists and audit
├── scripts/        command-line entry points (training, evaluation, statistics, analyses)
├── src/
│   ├── augment/    Cutout, CutMix, MixUp, guided operator (guided.py), patch pool, SaliencyMix
│   ├── data/       datasets, preprocessing, lesion-grouped splits
│   ├── eval/       metrics, calibration, external ISIC 2019 set
│   ├── explain/    attribution, baselines, faithfulness, sanity checks, shortcut interventions
│   ├── models/     timm backbones
│   ├── stats/      lesion-cluster and seed × lesion bootstrap, multiplicity corrections
│   ├── train/      trainer, soft-target loss, weighted sampler
│   └── utils/      configuration, I/O, reproducibility
└── tests/          pytest suite
```

## Statistical protocol

- **Primary family (confirmatory):** `guided` vs `classic` and vs `cutout_cutmix` × 3 backbones × 2
  domains × {Macro-F1, melanoma recall} = 24 tests, paired two-level bootstrap (10,000 replicates;
  each replicate resamples the 5 seeds and the test images by lesion cluster), Holm correction.
- **Exploratory families:** core, ablation, patch-control and five-split families, each corrected with
  Benjamini–Hochberg; AUROC comparisons form a separate secondary family.
- **Calibration:** 15-bin ECE and Brier score, reported as mean ± s.d. over seeds.

## Citation

If you use this code, please cite the article and the software:

```bibtex
@article{ladjailia2026guidance,
  title   = {Does occlusion-avoiding lesion guidance improve dermoscopic classification?
             A seed-aware controlled evaluation},
  author  = {Ladjailia, Ammar and Bouzid, Aida},
  journal = {Computers in Biology and Medicine},
  year    = {2026},
  note    = {Under review}
}

@software{ladjailia2026code,
  title     = {Code for: Does occlusion-avoiding lesion guidance improve dermoscopic classification?},
  author    = {Ladjailia, Ammar and Bouzid, Aida},
  year      = {2026},
  publisher = {Zenodo},
  version   = {1.0.0},
  doi       = {[10.5281/zenodo.25129807]}
}
```

A machine-readable citation is provided in [`CITATION.cff`](CITATION.cff).

## License and acknowledgements

The code is released under the [MIT License](LICENSE). The derived data on Zenodo are released under
CC BY-NC 4.0, following the licenses of the source datasets.

This work uses the HAM10000 dataset (Tschandl et al., *Sci. Data* 2018,
[doi:10.1038/sdata.2018.161](https://doi.org/10.1038/sdata.2018.161)) and the ISIC 2019 training data.
ISIC 2019 data is provided courtesy of the following sources: BCN_20000 Dataset: (c) Department of
Dermatology, Hospital Clínic de Barcelona; HAM10000 Dataset: (c) by ViDIR Group, Department of
Dermatology, Medical University of Vienna; MSK Dataset: (c) Anonymous
([arXiv:1710.05006](https://arxiv.org/abs/1710.05006), [arXiv:1902.03368](https://arxiv.org/abs/1902.03368)).
