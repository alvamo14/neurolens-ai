"""Sliding-window inference and sample ``.npz`` I/O."""

import numpy as np
import torch

from neurolens.config import load_config
from neurolens.inference import (
    binarize,
    enforce_hierarchy,
    predict_probabilities,
    predict_with_uncertainty,
)
from neurolens.model import build_model
from neurolens.samples import (
    bbox_slices,
    load_sample,
    make_synthetic_case,
    pick_stratified,
    save_sample,
)


def tiny_model() -> torch.nn.Module:
    cfg = load_config()
    cfg["model"]["init_filters"] = 8
    torch.manual_seed(0)
    return build_model(cfg).eval()


def test_sliding_window_matches_output_shape_and_range() -> None:
    img = torch.randn(4, 40, 44, 36)  # not a multiple of the ROI on purpose
    prob = predict_probabilities(tiny_model(), img, roi_size=(32, 32, 32), sw_batch_size=2,
                                 overlap=0.25)
    assert prob.shape == (3, 40, 44, 36)
    assert prob.min() >= 0 and prob.max() <= 1


def test_sliding_window_equals_full_forward_when_roi_covers_volume() -> None:
    model = tiny_model()
    img = torch.randn(4, 32, 32, 32)
    prob = predict_probabilities(model, img, roi_size=(32, 32, 32), overlap=0.0)
    with torch.no_grad():
        ref = torch.sigmoid(model(img[None]))[0]
    assert torch.allclose(prob, ref, atol=1e-5)


def test_tta_flips_keeps_shape() -> None:
    prob = predict_probabilities(tiny_model(), torch.randn(4, 32, 32, 32), roi_size=(32, 32, 32),
                                 tta_flips=True)
    assert prob.shape == (3, 32, 32, 32)


def test_uncertainty_matches_plain_prediction_and_is_bounded() -> None:
    model = tiny_model()
    img = torch.randn(4, 32, 32, 32)
    prob, std = predict_with_uncertainty(model, img, roi_size=(32, 32, 32), overlap=0.0)
    plain = predict_probabilities(model, img, roi_size=(32, 32, 32), overlap=0.0)
    assert torch.allclose(prob, plain, atol=1e-5)
    assert std.shape == prob.shape
    assert std.min() >= 0 and std.max() <= 0.5
    assert std.max() > 0  # flips do change the prediction of an untrained net


def test_binarize_and_hierarchy() -> None:
    m = binarize(np.array([[0.2, 0.7], [0.9, 0.4]]), 0.5)
    assert m.tolist() == [[0, 1], [1, 0]]
    raw = np.zeros((3, 2, 2, 2), np.uint8)
    raw[2, 0, 0, 0] = 1  # ET without TC/WT
    fixed = enforce_hierarchy(raw)
    assert fixed.sum() == 0


def test_npz_roundtrip(tmp_path) -> None:
    case = make_synthetic_case(shape=(32, 32, 32))
    path = tmp_path / "case.npz"
    save_sample(path, case, case["meta"])
    loaded = load_sample(path)
    assert loaded["image"].shape == case["image"].shape
    assert loaded["image"].dtype == np.float32
    assert np.allclose(loaded["image"], case["image"], atol=1e-2)  # float16 precision
    assert np.array_equal(loaded["gt"], case["gt"].astype(bool))
    assert loaded["meta"]["synthetic"] is True
    assert loaded["unc"].dtype == np.uint8 and loaded["unc"].shape == case["gt"].shape
    with np.load(path, allow_pickle=False) as z:
        assert z["image"].dtype == np.float16


def test_bbox_and_stratified_pick() -> None:
    mask = np.zeros((100, 100, 100), bool)
    mask[40:50, 40:50, 40:50] = True
    sl = bbox_slices(mask, margin=5, min_size=16)
    assert all(s.start == 35 and s.stop == 55 for s in sl)
    sizes = {f"p{i}": float(i) for i in range(20)}
    chosen = pick_stratified(sizes, 5)
    assert len(chosen) == 5 and chosen[0] == "p0" and chosen[-1] == "p19"
    assert chosen == pick_stratified(sizes, 5)


def test_postprocess_mask_et_min_and_hierarchy() -> None:
    from neurolens.inference import postprocess_mask

    m = np.zeros((3, 8, 8, 8), np.uint8)
    m[0, :4] = 1
    m[1, :2] = 1
    m[2, :1] = 1  # 64 ET voxels
    assert postprocess_mask(m, et_min_voxels=100)[2].sum() == 0
    assert postprocess_mask(m, et_min_voxels=50)[2].sum() == 64
    assert postprocess_mask(m, et_min_voxels=0).tolist() == m.tolist()
    odd = m.copy()
    odd[2, 7] = 1  # ET outside TC
    assert postprocess_mask(odd, hierarchy=True)[2, 7].sum() == 0
    assert (m == postprocess_mask(m)).all() and postprocess_mask(m) is not m


def test_flip_passes_first_is_plain_prediction() -> None:
    from neurolens.inference import flip_passes

    model = tiny_model()
    img = torch.randn(4, 32, 32, 32)
    runs = flip_passes(model, img, roi_size=(32, 32, 32), overlap=0.0)
    plain = predict_probabilities(model, img, roi_size=(32, 32, 32), overlap=0.0)
    assert len(runs) == 4 and torch.allclose(runs[0], plain, atol=1e-5)
    avg = predict_with_uncertainty(model, img, roi_size=(32, 32, 32), overlap=0.0, average=True)[0]
    assert torch.allclose(avg, torch.stack(runs).mean(0), atol=1e-5)
