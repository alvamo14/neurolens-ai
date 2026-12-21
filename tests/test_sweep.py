"""Option-selection logic of the validation sweep."""

from neurolens.sweep import BASELINE, grid, key, select_best


def test_grid_starts_with_baseline_and_is_unique() -> None:
    g = grid()
    assert g[0] == BASELINE
    assert len({key(c) for c in g}) == len(g) == 16
    assert len(grid((0, 500, 1000, 2000, 4000))) == 20


def test_keeps_baseline_when_gain_is_too_small() -> None:
    b = key(BASELINE)
    scores = {b: 0.800, "tta=1,hier=0,et_min=0": 0.8015}
    assert select_best(scores, b, min_gain=0.002) == (b, False)


def test_switches_when_gain_is_enough() -> None:
    b = key(BASELINE)
    scores = {b: 0.800, "tta=1,hier=0,et_min=0": 0.805, "tta=0,hier=1,et_min=0": 0.801}
    assert select_best(scores, b, min_gain=0.002) == ("tta=1,hier=0,et_min=0", True)


def test_ties_prefer_baseline() -> None:
    b = key(BASELINE)
    assert select_best({b: 0.8, "tta=1,hier=0,et_min=0": 0.8}, b) == (b, False)
