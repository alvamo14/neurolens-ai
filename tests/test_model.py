"""Model builder, forward pass shapes, fp16 weight round-trip and label mapping."""

import torch

from neurolens.config import load_config
from neurolens.model import build_model, load_weights, save_weights_fp16
from neurolens.transforms import GPUAugment, brats_labels_to_regions


def small_cfg() -> dict:
    cfg = load_config()
    cfg["model"]["init_filters"] = 8
    return cfg


def test_forward_shape() -> None:
    model = build_model(small_cfg()).eval()
    x = torch.randn(1, 4, 32, 32, 32)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (1, 3, 32, 32, 32)
    assert torch.isfinite(y).all()


def test_default_config_builds_16_filters() -> None:
    cfg = load_config()
    assert cfg["model"]["init_filters"] == 16
    assert build_model(cfg).init_filters == 16


def test_fp16_roundtrip(tmp_path) -> None:
    model = build_model(small_cfg()).eval()
    path = tmp_path / "w.pt"
    save_weights_fp16(model, path, {"epoch": 3})
    ckpt = torch.load(path, weights_only=True)
    floats = [v for v in ckpt["state_dict"].values() if v.is_floating_point()]
    assert floats and all(v.dtype == torch.float16 for v in floats)

    fresh = build_model(small_cfg())
    meta = load_weights(fresh, path)
    assert meta["epoch"] == 3
    assert all(p.dtype == torch.float32 for p in fresh.parameters())
    x = torch.randn(1, 4, 32, 32, 32)
    with torch.no_grad():
        diff = (model(x) - fresh(x)).abs().max().item()
    assert diff < 0.1  # fp16 quantisation error only


def test_brats_label_to_regions() -> None:
    seg = torch.tensor([[[0, 1, 2, 4]]]).unsqueeze(0).float()  # (1,1,1,4)
    r = brats_labels_to_regions(seg)
    assert r.shape == (3, 1, 1, 4)
    assert r[0].flatten().tolist() == [0, 1, 1, 1]  # WT
    assert r[1].flatten().tolist() == [0, 1, 0, 1]  # TC
    assert r[2].flatten().tolist() == [0, 0, 0, 1]  # ET


def test_gpu_augment_keeps_shapes_and_label_values() -> None:
    aug = GPUAugment(flip_prob=1.0)
    img = torch.randn(2, 4, 8, 8, 8)
    lab = (torch.rand(2, 3, 8, 8, 8) > 0.5).float()
    oi, ol = aug(img, lab)
    assert oi.shape == img.shape and ol.shape == lab.shape
    assert set(ol.unique().tolist()) <= {0.0, 1.0}
    assert ol.sum() == lab.sum()
