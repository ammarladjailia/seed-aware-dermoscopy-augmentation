# Data

The images are not part of this repository. Both datasets are distributed under the
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) license by their authors.

## 1. Download

| Dataset | Source | Files needed |
|---|---|---|
| HAM10000 | Harvard Dataverse, [doi:10.7910/DVN/DBW86T](https://doi.org/10.7910/DVN/DBW86T) | `HAM10000_metadata.csv`, `HAM10000_images_part_1/`, `HAM10000_images_part_2/`, lesion segmentations |
| ISIC 2019 (training set) | [ISIC 2019 challenge](https://challenge2019.isic-archive.com/) | `ISIC_2019_Training_Input/`, `ISIC_2019_Training_GroundTruth.csv`, `ISIC_2019_Training_Metadata.csv` |

## 2. Expected layout

```
data/raw/
├── HAM10000_metadata.csv
├── HAM10000_images_part_1/                 ISIC_0024306.jpg, ...
├── HAM10000_images_part_2/
├── HAM10000_segmentations/
│   └── HAM10000_segmentations_lesion_tschandl/   ISIC_0024306_segmentation.png, ...
└── isic2019/
    ├── ISIC_2019_Training_GroundTruth.csv
    ├── ISIC_2019_Training_Metadata.csv
    └── ISIC_2019_Training_Input/           ISIC_0000000.jpg, ...
```

Paths can be changed in `configs/data.yaml`. Images are resized once to 224 × 224 (bicubic) and cached
as `.npy` files in `data/cache/` on first use.

## 3. Fixed assignments shipped with the code

- `splits/split_v1.csv`: primary split, 70/10/20 grouped by `lesion_id` (10 stratified group folds:
  folds 0–6 train, 7 validation, 8–9 test); 7,011 / 1,002 / 2,002 images and no lesion shared
  between subsets.
- `splits/split_rot{1..4}.csv`: four rotations of the test folds; the five test sets are disjoint and
  together cover all of HAM10000.
- `../output/isic2019_dedup_manifest.csv`: external test set. ISIC 2019 is restricted to the seven
  HAM10000 classes (SCC and UNK excluded), images matching HAM10000 by `image_id` or `lesion_id` are
  removed (9,818), and 237 internal near-duplicates are removed by `scripts/dedup_isic2019.py`,
  leaving 14,648 images.
