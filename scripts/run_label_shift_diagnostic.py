"""Label-shift diagnostic on deduplicated ISIC 2019 (no retraining).

ISIC 2019 has a very different class prevalence from HAM10000. We re-weight the cached softmax
outputs p(y|x) to a target prior pi_t:  p'(y|x) ∝ p(y|x) * pi_t(y) / pi_s(y).
pi_s is the model's implicit source prior, estimated per run as its mean predicted probability on
HAM10000 test. Despite the weighted sampler, these means track HAM prevalence, not a uniform prior.

Variants
  raw     : unadjusted probabilities.
  em      : pi_t estimated without labels by EM (Saerens et al., 2002). This is a realistic correction.
  oracle  : pi_t equal to the true ISIC 2019 class prevalence. This is an upper bound that uses
            test labels, so it is diagnostic only.

Outputs (results_v2/label_shift/)
  label_shift_runs.csv     one row per run x variant
  label_shift_summary.csv  mean +/- std over seeds per model x aug x variant
  label_shift_pairs.csv    seed-paired differences of guided vs classic / cutout_cutmix
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score

from src.eval.calibration import compute_ece

MEL = 4  # index of "mel" in the class list akiec, bcc, bkl, df, mel, nv, vasc


def reweight(p: np.ndarray, pi_t: np.ndarray, pi_s: np.ndarray) -> np.ndarray:
    q = p * (pi_t / pi_s)[None, :]
    return q / q.sum(axis=1, keepdims=True)


def em_prior(p: np.ndarray, pi_s: np.ndarray, n_iter: int = 200, tol: float = 1e-8) -> np.ndarray:
    pi_t = pi_s.copy()
    for _ in range(n_iter):
        new = reweight(p, pi_t, pi_s).mean(axis=0)
        if np.abs(new - pi_t).max() < tol:
            return new
        pi_t = new
    return pi_t


def metrics(p: np.ndarray, y: np.ndarray) -> dict:
    pred = p.argmax(axis=1)
    return {
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "mel_recall": recall_score(y == MEL, pred == MEL, zero_division=0),
        "ece": compute_ece(p, y, n_bins=15)["ece"],
    }


def main() -> None:
    """--all-seeds: also read phase-6 predictions (seeds 3-4 of EfficientNet-B0/DeiT-Small), so every
    backbone has 5 seeds; outputs then go to results_v2/label_shift_5seeds (default outputs unchanged)."""
    all_seeds = "--all-seeds" in sys.argv[1:]
    root = Path(__file__).resolve().parents[1]
    pred_dir = root / "results_v2" / "predictions"
    out = root / "results_v2" / ("label_shift_5seeds" if all_seeds else "label_shift")
    out.mkdir(parents=True, exist_ok=True)

    y = pd.read_csv(pred_dir / "isic2019_dedup_manifest.csv")["label"].to_numpy()
    k = 7
    pi_oracle = np.bincount(y, minlength=k) / len(y)

    rows = []
    dirs = [pred_dir] + ([root / "results_v2" / "phase6" / "predictions"] if all_seeds else [])
    for f in sorted(f for d in dirs for f in (d / "isic2019_dedup").glob("*.npy")):
        model, aug, seed = f.stem.split("__")
        p = np.load(f).astype(np.float64)
        pi_s = np.load(f.parents[1] / "ham_test" / f.name).astype(np.float64).mean(axis=0)
        assert p.shape == (len(y), k), f
        pi_em = em_prior(p, pi_s)
        for variant, q in (("raw", p), ("em", reweight(p, pi_em, pi_s)), ("oracle", reweight(p, pi_oracle, pi_s))):
            r = {"model": model, "aug": aug, "seed": int(seed.replace("seed", "")), "variant": variant}
            r.update(metrics(q, y))
            if variant == "em":
                r.update({f"pi_em_{c}": v for c, v in enumerate(pi_em)})
            rows.append(r)
    runs = pd.DataFrame(rows)
    runs.to_csv(out / "label_shift_runs.csv", index=False)

    mets = ["macro_f1", "balanced_accuracy", "mel_recall", "ece"]
    summ = runs.groupby(["model", "aug", "variant"])[mets].agg(["mean", "std"])
    summ.columns = [f"{m}_{s}" for m, s in summ.columns]
    summ.reset_index().to_csv(out / "label_shift_summary.csv", index=False)

    pairs = []
    for (model, variant), g in runs.groupby(["model", "variant"]):
        piv = g.pivot(index="seed", columns="aug", values=mets)
        for comp in ("classic", "cutout_cutmix"):
            for m in mets:
                a, b = piv[(m, "guided")], piv[(m, comp)]
                ok = a.notna() & b.notna()
                d = (a[ok] - b[ok]).to_numpy()
                p_t = scipy_stats.ttest_rel(a[ok], b[ok]).pvalue if len(d) > 1 else np.nan
                pairs.append({"model": model, "variant": variant, "comparison": f"guided_vs_{comp}",
                              "metric": m, "n_seeds": len(d), "mean_delta": d.mean(),
                              "seeds_positive": int((d > 0).sum()), "p_t": p_t})
    pd.DataFrame(pairs).to_csv(out / "label_shift_pairs.csv", index=False)
    print("ISIC prevalence:", np.round(pi_oracle, 3))
    print(runs.groupby(["model", "variant"])[mets].mean().round(3))


if __name__ == "__main__":
    main()
