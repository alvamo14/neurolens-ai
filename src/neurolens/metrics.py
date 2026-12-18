"""Numpy/scipy-only metrics: Dice, HD95, volumes and patient-level bootstrap CIs.

Conventions for empty masks (reported explicitly, never hidden):
- Dice: both empty -> 1.0; exactly one empty -> 0.0 (BraTS challenge convention).
- HD95: both empty -> 0.0; exactly one empty -> NaN (undefined distance).
Summaries use "present" patients (non-empty ground truth) as the primary statistic and
report the number of empty-GT cases and false positives on them separately.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy import ndimage


def _as_bool(x: np.ndarray) -> np.ndarray:
    return np.asarray(x).astype(bool)


def dice_score(pred: np.ndarray, gt: np.ndarray) -> float:
    """Dice coefficient between two binary masks (empty-mask convention in module doc)."""
    p, g = _as_bool(pred), _as_bool(gt)
    if p.shape != g.shape:
        raise ValueError(f"Shape mismatch: {p.shape} vs {g.shape}")
    denom = p.sum() + g.sum()
    if denom == 0:
        return 1.0
    return float(2.0 * np.logical_and(p, g).sum() / denom)


def _surface(mask: np.ndarray) -> np.ndarray:
    """Boundary voxels of a binary mask (mask minus its 6-connected erosion)."""
    return mask & ~ndimage.binary_erosion(mask, structure=ndimage.generate_binary_structure(3, 1))


def hd95(
    pred: np.ndarray, gt: np.ndarray, spacing: Sequence[float] = (1.0, 1.0, 1.0)
) -> float:
    """95th percentile symmetric Hausdorff distance in mm (empty-mask convention above)."""
    p, g = _as_bool(pred), _as_bool(gt)
    if p.shape != g.shape:
        raise ValueError(f"Shape mismatch: {p.shape} vs {g.shape}")
    if not p.any() and not g.any():
        return 0.0
    if not p.any() or not g.any():
        return float("nan")
    sp, sg = _surface(p), _surface(g)
    dist_to_g = ndimage.distance_transform_edt(~sg, sampling=spacing)
    dist_to_p = ndimage.distance_transform_edt(~sp, sampling=spacing)
    d = np.concatenate([dist_to_g[sp], dist_to_p[sg]])
    return float(np.percentile(d, 95))


def volume_cm3(mask: np.ndarray, spacing: Sequence[float] = (1.0, 1.0, 1.0)) -> float:
    """Volume of a binary mask in cm^3 (1 cm^3 = 1000 mm^3)."""
    voxel_mm3 = float(np.prod(spacing))
    return float(_as_bool(mask).sum() * voxel_mm3 / 1000.0)


def region_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    spacing: Sequence[float] = (1.0, 1.0, 1.0),
    regions: Sequence[str] = ("WT", "TC", "ET"),
) -> dict[str, dict[str, Any]]:
    """Per-region metrics for ``(R, X, Y, Z)`` binary arrays of one patient."""
    if pred.shape != gt.shape or pred.shape[0] != len(regions):
        raise ValueError("pred/gt must have identical shape (R, X, Y, Z) with R=len(regions)")
    out: dict[str, dict[str, Any]] = {}
    for i, name in enumerate(regions):
        p, g = _as_bool(pred[i]), _as_bool(gt[i])
        out[name] = {
            "dice": dice_score(p, g),
            "hd95_mm": hd95(p, g, spacing),
            "vol_pred_cm3": volume_cm3(p, spacing),
            "vol_gt_cm3": volume_cm3(g, spacing),
            "gt_empty": not bool(g.any()),
            "pred_empty": not bool(p.any()),
        }
    return out


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 10000,
    ci: float = 0.95,
    seed: int = 0,
    stat: str = "mean",
) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean (or median) resampling patients with replacement."""
    v = np.asarray([x for x in values if not np.isnan(x)], dtype=float)
    if v.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n_resamples, v.size))
    sample = v[idx]
    stats = sample.mean(axis=1) if stat == "mean" else np.median(sample, axis=1)
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(stats, [alpha, 1.0 - alpha])
    return float(lo), float(hi)


def summarize(
    values: Sequence[float], n_resamples: int = 10000, ci: float = 0.95, seed: int = 0
) -> dict[str, Any]:
    """Mean, median, std and bootstrap CI over valid (non-NaN) values."""
    v = np.asarray(values, dtype=float)
    valid = v[~np.isnan(v)]
    if valid.size == 0:
        return {"n": 0, "mean": None, "median": None, "std": None, "ci_low": None, "ci_high": None}
    lo, hi = bootstrap_ci(valid, n_resamples, ci, seed)
    return {
        "n": int(valid.size),
        "mean": float(valid.mean()),
        "median": float(np.median(valid)),
        "std": float(valid.std(ddof=1)) if valid.size > 1 else 0.0,
        "ci_low": lo,
        "ci_high": hi,
    }


def aggregate(
    per_patient: dict[str, dict[str, dict[str, Any]]],
    regions: Sequence[str] = ("WT", "TC", "ET"),
    n_resamples: int = 10000,
    ci: float = 0.95,
    seed: int = 0,
) -> dict[str, dict[str, Any]]:
    """Aggregate per-patient metrics into per-region summaries.

    ``dice_present`` / ``hd95_present`` use only patients with non-empty GT (primary numbers).
    ``dice_all`` applies the empty-mask convention to every patient. Empty-GT cases and
    false positives on them are counted separately so ET-free patients are not hidden.
    """
    out: dict[str, dict[str, Any]] = {}
    for r in regions:
        rows = [m[r] for m in per_patient.values()]
        present = [x for x in rows if not x["gt_empty"]]
        empty = [x for x in rows if x["gt_empty"]]
        vp = np.array([x["vol_pred_cm3"] for x in present]) if present else np.array([])
        vg = np.array([x["vol_gt_cm3"] for x in present]) if present else np.array([])
        out[r] = {
            "n_patients": len(rows),
            "n_gt_empty": len(empty),
            "n_false_positive_on_empty_gt": sum(not x["pred_empty"] for x in empty),
            "dice_present": summarize([x["dice"] for x in present], n_resamples, ci, seed),
            "dice_all": summarize([x["dice"] for x in rows], n_resamples, ci, seed),
            "hd95_present_mm": summarize([x["hd95_mm"] for x in present], n_resamples, ci, seed),
            "volume_abs_error_cm3": summarize(
                list(np.abs(vp - vg)), n_resamples, ci, seed
            ),
            "volume_pearson_r": (
                float(np.corrcoef(vp, vg)[0, 1]) if len(present) > 2 and vp.std() > 0 else None
            ),
        }
    return out
