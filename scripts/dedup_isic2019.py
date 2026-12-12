"""External-set screening: ISIC 2019 near-duplicate audit and deduplicated manifest.

Reproduces output/isic_near_duplicates_audit.csv, output/isic2019_removed_near_duplicates.csv and
output/isic2019_dedup_manifest.csv (14,648 images) from the raw datasets.

Steps
  1. ISIC 2019 restricted to the 7 shared classes (SCC, UNK excluded) and stripped of images that match
     HAM10000 by image_id or lesion_id (src/eval/external.py): 14,885 candidates.
  2. Perceptual hashes on the cached 224x224 RGB images (uint8, OpenCV grey, INTER_AREA):
     pHash = sign of the 8x8 low-frequency DCT block of a 32x32 thumbnail against its median (64 bits),
     dHash = horizontal gradient sign of a 9x8 thumbnail (64 bits).
     Candidate pairs: Hamming(pHash) <= 6 and Hamming(dHash) <= 6.
  3. Candidates are confirmed on 32x32 RGB thumbnails (INTER_AREA): mean absolute error (MAE_32) and
     Pearson correlation (r_32).
       ISIC vs HAM10000 (all 10,015 images): near-duplicate if MAE_32 <= 5 or r_32 >= 0.95.
       ISIC internal: strict near-duplicate if MAE_32 <= 5 and r_32 >= 0.98.
  4. Strict internal pairs are grouped into connected components; the smallest image_id of each
     component is kept and the others are removed.

Usage
  python scripts/dedup_isic2019.py                       # writes to output/
  python scripts/dedup_isic2019.py --out-dir /tmp/dedup --check   # compare with the files in output/
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.data.dataset import resolve_image_paths
from src.data.preprocessing import resize_and_cache_image
from src.eval.external import load_isic2019_dataframe
from src.utils.config import load_yaml

HASH_MAX = 6
MAE_MAX = 5.0
CORR_CROSS = 0.95
CORR_STRICT = 0.98


def phash_dhash(img: np.ndarray) -> tuple:
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    s = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(s)[:8, :8]
    ph = np.packbits((d > np.median(d)).flatten()).view(">u8")[0]
    t = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA).astype(np.float64)
    dh = np.packbits((t[:, 1:] > t[:, :-1]).flatten()).view(">u8")[0]
    return np.uint64(ph), np.uint64(dh)


def thumb32(img: np.ndarray) -> np.ndarray:
    return cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float64)


def load_images(ids, paths, cache_dir: Path):
    out = {}
    for i in tqdm(ids, desc=cache_dir.name, leave=False):
        out[i] = resize_and_cache_image(paths[i], cache_dir / f"{i}.npy", 224)
    return out


def hash_table(imgs: dict, ids: list):
    h = np.array([phash_dhash(imgs[i]) for i in ids], dtype=np.uint64)
    return h[:, 0], h[:, 1]


def candidate_pairs(pa, da, pb, db, same: bool, block: int = 512):
    """Index pairs (i, j) with Hamming(pHash) <= 6 and Hamming(dHash) <= 6 (i < j when same)."""
    pairs = []
    for s in range(0, len(pa), block):
        hp = np.bitwise_count(pa[s:s + block, None] ^ pb[None, :])
        hd = np.bitwise_count(da[s:s + block, None] ^ db[None, :])
        ii, jj = np.nonzero((hp <= HASH_MAX) & (hd <= HASH_MAX))
        ii = ii + s
        keep = ii < jj if same else np.ones_like(ii, dtype=bool)
        pairs += [(int(i), int(j), int(hp[i - s, j]), int(hd[i - s, j])) for i, j in zip(ii[keep], jj[keep])]
    return pairs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", default="output")
    ap.add_argument("--check", action="store_true", help="compare outputs with the reference files in output/")
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    cfg = load_yaml(str(root / "configs" / "data.yaml"))
    cache = Path(cfg.get("preprocessing", {}).get("cache_dir", "data/cache"))
    cache = cache if cache.is_absolute() else root / cache
    out = Path(args.out_dir)
    out = out if out.is_absolute() else root / out
    out.mkdir(parents=True, exist_ok=True)

    ham_csv = root / cfg["ham10000"]["metadata_csv"]
    isic_cfg = dict(cfg)
    isic_cfg["isic2019"] = {k: (str(root / v) if k.endswith("_csv") else v) for k, v in cfg["isic2019"].items()}
    isic, stats = load_isic2019_dataframe(isic_cfg, ham_csv)
    print("ISIC 2019 after class mapping and HAM10000 id/lesion matching:", stats)
    ham = pd.read_csv(ham_csv)

    isic_ids = isic["image_id"].astype(str).tolist()
    ham_ids = ham["image_id"].astype(str).tolist()
    isic_paths = resolve_image_paths(isic_ids, [root / cfg["isic2019"]["image_dir"]])
    ham_paths = resolve_image_paths(ham_ids, [root / d for d in cfg["ham10000"]["image_dirs"]])
    isic_img = load_images(isic_ids, isic_paths, cache / "isic2019_224")
    ham_img = load_images(ham_ids, ham_paths, cache / "images_224")

    pi, di = hash_table(isic_img, isic_ids)
    ph, dh = hash_table(ham_img, ham_ids)
    lesion = dict(zip(ham["image_id"].astype(str), ham["lesion_id"]))
    split_csv = root / cfg["split"]["csv_path"]
    split_of = dict(zip(*pd.read_csv(split_csv)[["image_id", "split"]].T.values)) if split_csv.exists() else {}
    isic_dx = dict(zip(isic["image_id"].astype(str), isic["dx"]))
    isic_les = dict(zip(isic["image_id"].astype(str), isic["lesion_id"]))
    ham_dx = dict(zip(ham["image_id"].astype(str), ham["dx"]))

    rows = []
    for kind, pairs, ids_b, imgs_b in (("isic_vs_ham", candidate_pairs(pi, di, ph, dh, same=False), ham_ids, ham_img),
                                       ("isic_internal", candidate_pairs(pi, di, pi, di, same=True), isic_ids, isic_img)):
        for i, j, hp, hd in pairs:
            a, b = isic_ids[i], ids_b[j]
            x, y = thumb32(isic_img[a]), thumb32(imgs_b[b])
            ham_side = kind == "isic_vs_ham"
            rows.append({"pair_type": kind, "img_a": a, "dx_a": isic_dx[a], "lesion_a": isic_les[a],
                         "img_b": b, "dx_b": ham_dx[b] if ham_side else isic_dx[b],
                         "lesion_b": lesion[b] if ham_side else isic_les[b],
                         "split_b": split_of.get(b, "") if ham_side else "",
                         "phash_dist": hp, "dhash_dist": hd,
                         "mae_32": round(float(np.abs(x - y).mean()), 3),
                         "corr_32": round(float(np.corrcoef(x.ravel(), y.ravel())[0, 1]), 4)})
    audit = pd.DataFrame(rows)
    cross = audit[audit.pair_type == "isic_vs_ham"]
    internal = audit[audit.pair_type == "isic_internal"]
    n_cross = int(((cross.mae_32 <= MAE_MAX) | (cross.corr_32 >= CORR_CROSS)).sum())
    strict = internal[(internal.mae_32 <= MAE_MAX) & (internal.corr_32 >= CORR_STRICT)]
    print(f"ISIC vs HAM10000: {len(cross)} candidate pairs, {n_cross} confirmed near-duplicates")
    print(f"ISIC internal: {len(internal)} candidate pairs, {len(strict)} strict near-duplicates")

    # Connected components over strict pairs (union-find); keep the smallest image_id per component.
    parent = {}

    def find(u):
        parent.setdefault(u, u)
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    for a, b in zip(strict.img_a, strict.img_b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    comps = {}
    for u in list(parent):
        comps.setdefault(find(u), []).append(u)
    removed = sorted((u, min(c)) for c in comps.values() for u in c if u != min(c))
    removed_df = pd.DataFrame(removed, columns=["image_id", "kept_cluster_rep"])
    manifest = isic[~isic["image_id"].isin(removed_df["image_id"])][["image_id", "lesion_id", "dx"]]
    print(f"{len(comps)} clusters, {sum(map(len, comps.values()))} images, {len(removed_df)} removed "
          f"-> {len(manifest)} images in the deduplicated set")

    audit.to_csv(out / "isic_near_duplicates_audit.csv", index=False)
    removed_df.to_csv(out / "isic2019_removed_near_duplicates.csv", index=False)
    manifest.to_csv(out / "isic2019_dedup_manifest.csv", index=False)

    if args.check:
        ref = root / "output"
        key = ["pair_type", "img_a", "img_b"]
        ra = pd.read_csv(ref / "isic_near_duplicates_audit.csv").sort_values(key).reset_index(drop=True)
        na = audit.sort_values(key).reset_index(drop=True)
        same_pairs = ra[key].equals(na[key])
        same_vals = same_pairs and np.allclose(ra[["phash_dist", "dhash_dist", "mae_32", "corr_32"]],
                                               na[["phash_dist", "dhash_dist", "mae_32", "corr_32"]])
        rr = pd.read_csv(ref / "isic2019_removed_near_duplicates.csv").sort_values("image_id").reset_index(drop=True)
        rm = pd.read_csv(ref / "isic2019_dedup_manifest.csv")
        print(f"check: audit pairs identical={same_pairs}, audit values identical={same_vals}, "
              f"removed list identical={rr.equals(removed_df.reset_index(drop=True))}, "
              f"manifest ids identical={set(rm.image_id) == set(manifest.image_id)}")


if __name__ == "__main__":
    main()
