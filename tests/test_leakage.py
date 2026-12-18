"""Patient-level split integrity: no patient may appear in more than one split."""

import json

import pytest

from neurolens.dataset import load_splits, make_splits, save_splits

RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
IDS = [f"BraTS20_Training_{i:03d}" for i in range(1, 370)]


def test_no_patient_overlap() -> None:
    s = make_splits(IDS, RATIOS, seed=42)
    train, val, test = set(s["train"]), set(s["val"]), set(s["test"])
    assert train & val == set()
    assert train & test == set()
    assert val & test == set()


def test_splits_cover_all_patients_exactly_once() -> None:
    s = make_splits(IDS, RATIOS, seed=42)
    all_ids = s["train"] + s["val"] + s["test"]
    assert len(all_ids) == len(set(all_ids)) == len(IDS)
    assert set(all_ids) == set(IDS)


def test_ratios_are_respected() -> None:
    s = make_splits(IDS, RATIOS, seed=42)
    n = len(IDS)
    assert abs(len(s["train"]) - 0.70 * n) <= 1
    assert abs(len(s["val"]) - 0.15 * n) <= 1
    assert abs(len(s["test"]) - 0.15 * n) <= 2


def test_deterministic_and_order_independent() -> None:
    a = make_splits(IDS, RATIOS, seed=42)
    b = make_splits(list(reversed(IDS)), RATIOS, seed=42)
    assert a == b
    assert a != make_splits(IDS, RATIOS, seed=7)


def test_bad_ratios_rejected() -> None:
    with pytest.raises(ValueError):
        make_splits(IDS, {"train": 0.5, "val": 0.2, "test": 0.2}, seed=1)


def test_saved_splits_roundtrip_and_disjoint(tmp_path) -> None:
    path = tmp_path / "splits.json"
    save_splits(make_splits(IDS, RATIOS, 42), path, 42)
    loaded = load_splits(path)
    assert set(loaded["train"]) & set(loaded["val"]) == set()
    assert set(loaded["train"]) & set(loaded["test"]) == set()
    assert set(loaded["val"]) & set(loaded["test"]) == set()
    assert json.loads(path.read_text())["seed"] == 42


def test_committed_splits_file_has_no_leakage_if_present() -> None:
    """If reports/splits.json exists (after training), it must be leak-free."""
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "reports" / "splits.json"
    if not path.exists():
        pytest.skip("reports/splits.json not generated yet")
    s = load_splits(path)
    assert set(s["train"]) & set(s["val"]) == set()
    assert set(s["train"]) & set(s["test"]) == set()
    assert set(s["val"]) & set(s["test"]) == set()
