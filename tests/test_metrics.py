"""Metric unit tests on synthetic masks."""

import numpy as np
import pytest

from neurolens.metrics import (
    aggregate,
    bootstrap_ci,
    dice_score,
    hd95,
    region_metrics,
    volume_cm3,
)


def cube(shape=(40, 40, 40), lo=10, hi=20) -> np.ndarray:
    m = np.zeros(shape, bool)
    m[lo:hi, lo:hi, lo:hi] = True
    return m


def test_dice_identical_and_disjoint() -> None:
    a = cube()
    assert dice_score(a, a) == 1.0
    b = np.zeros_like(a)
    b[30:35, 30:35, 30:35] = True
    assert dice_score(a, b) == 0.0


def test_dice_half_overlap() -> None:
    a = cube(lo=10, hi=20)  # 1000 voxels
    b = cube(lo=15, hi=25)  # 1000 voxels, overlap 5*5*5 = 125 ... computed below
    inter = 5 * 5 * 5
    assert dice_score(a, b) == pytest.approx(2 * inter / 2000)


def test_dice_empty_conventions() -> None:
    e = np.zeros((10, 10, 10), bool)
    assert dice_score(e, e) == 1.0
    assert dice_score(cube((10, 10, 10), 2, 5), e) == 0.0


def test_dice_shape_mismatch() -> None:
    with pytest.raises(ValueError):
        dice_score(np.zeros((3, 3, 3)), np.zeros((4, 4, 4)))


def test_hd95_identical_is_zero() -> None:
    a = cube()
    assert hd95(a, a) == 0.0


def test_hd95_known_shift_and_spacing() -> None:
    a = cube(lo=10, hi=20)
    b = np.roll(a, 3, axis=0)  # shifted 3 voxels along x
    assert hd95(a, b) == pytest.approx(3.0, abs=0.51)
    # Anisotropic spacing scales the distance along x.
    assert hd95(a, b, spacing=(2.0, 1.0, 1.0)) == pytest.approx(6.0, abs=1.01)


def test_hd95_empty_handling() -> None:
    e = np.zeros((10, 10, 10), bool)
    assert hd95(e, e) == 0.0
    assert np.isnan(hd95(cube((10, 10, 10), 2, 5), e))


def test_volume_cm3() -> None:
    m = np.zeros((20, 20, 20), bool)
    m[:10, :10, :10] = True  # 1000 voxels
    assert volume_cm3(m) == pytest.approx(1.0)  # 1000 mm^3 = 1 cm^3
    assert volume_cm3(m, (2.0, 1.0, 1.0)) == pytest.approx(2.0)


def test_region_metrics_flags_empty_et() -> None:
    wt, tc = cube(), cube(lo=12, hi=18)
    et = np.zeros_like(wt)
    gt = np.stack([wt, tc, et])
    out = region_metrics(gt, gt)
    assert out["WT"]["dice"] == 1.0 and not out["WT"]["gt_empty"]
    assert out["ET"]["gt_empty"] and out["ET"]["dice"] == 1.0
    assert out["WT"]["vol_gt_cm3"] == pytest.approx(1.0)


def test_bootstrap_ci_contains_mean_and_is_seeded() -> None:
    rng = np.random.default_rng(0)
    v = rng.uniform(0.6, 0.95, size=60)
    lo, hi = bootstrap_ci(v, n_resamples=2000, seed=1)
    assert lo < v.mean() < hi
    assert (lo, hi) == bootstrap_ci(v, n_resamples=2000, seed=1)
    assert all(np.isnan(bootstrap_ci([], 10)))


def test_aggregate_separates_empty_gt() -> None:
    wt = cube()
    et_present = cube(lo=12, hi=15)
    empty = np.zeros_like(wt)
    p1 = region_metrics(np.stack([wt, wt, et_present]), np.stack([wt, wt, et_present]))
    p2 = region_metrics(np.stack([wt, wt, et_present]), np.stack([wt, wt, empty]))  # false positive
    p3 = region_metrics(np.stack([wt, wt, empty]), np.stack([wt, wt, empty]))
    agg = aggregate({"a": p1, "b": p2, "c": p3}, n_resamples=200)
    et = agg["ET"]
    assert et["n_gt_empty"] == 2
    assert et["n_false_positive_on_empty_gt"] == 1
    assert et["dice_present"]["n"] == 1 and et["dice_present"]["mean"] == 1.0
    assert et["dice_all"]["n"] == 3
    assert et["dice_all"]["mean"] == pytest.approx((1.0 + 0.0 + 1.0) / 3)
