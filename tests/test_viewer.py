"""Viewer payload packing and HTML injection."""

import json
from pathlib import Path

import numpy as np

from neurolens.samples import make_synthetic_case
from neurolens.viewer import build_payload, decode_payload, render_html

TEMPLATE = Path(__file__).resolve().parents[1] / "app" / "viewer.html"


def case(shape=(24, 28, 20)) -> dict:
    c = make_synthetic_case(shape=shape)
    c["image"] = c["image"].astype(np.float16).astype(np.float32)
    c["gt"] = c["gt"].astype(bool)
    c["pred"] = c["pred"].astype(bool)
    return c


def test_payload_layout_roundtrip() -> None:
    c = case()
    p = build_payload(c)
    nx, ny, nz = p["dims"]
    v = nx * ny * nz
    buf = decode_payload(p)
    assert buf.size == v * (4 + 1 + 1 + 3 + 1)  # 4 modalities, gt, pred, 3 unc. maps, solid
    gt = buf[4 * v : 5 * v].reshape(nx, ny, nz)
    pred = buf[5 * v : 6 * v].reshape(nx, ny, nz)
    for bit in range(3):
        assert np.array_equal(((gt >> bit) & 1).astype(bool), c["gt"][bit])
        assert np.array_equal(((pred >> bit) & 1).astype(bool), c["pred"][bit])
    assert p["has_uncertainty"] and p["modalities"] == ["FLAIR", "T1ce", "T1", "T2"]


def test_payload_without_uncertainty_is_zero_filled() -> None:
    c = case()
    c["unc"] = None
    p = build_payload(c)
    v = int(np.prod(p["dims"]))
    assert not p["has_uncertainty"]
    assert decode_payload(p)[6 * v : 9 * v].max() == 0


def test_images_keep_dark_tissue_and_mark_the_brain() -> None:
    c = case()
    brain = (c["image"] != 0).any(0)
    c["image"] = np.where(brain, c["image"] - c["image"][:, brain].mean(1)[:, None, None, None], 0)
    p = build_payload(c)
    v = brain.size
    flair = decode_payload(p)[:v].reshape(p["dims"])
    assert np.array_equal(flair > 0, brain)
    assert np.unique(flair[brain & (c["image"][0] < 0)]).size > 10  # not crushed to black


def test_solid_masks_are_nested_and_contain_the_tumor() -> None:
    c = case()
    p = build_payload(c)
    v = int(np.prod(p["dims"]))
    bits = decode_payload(p)[9 * v :].reshape(p["dims"])
    tissue, solid = (bits & 1).astype(bool), (bits & 2).astype(bool)
    assert not (tissue & ~solid).any()
    assert tissue[c["gt"][2]].all()
    assert 0 < p["brain_surface"] < 1


def test_html_has_strict_json_and_no_placeholder() -> None:
    c = case()
    c["meta"]["metrics"]["ET"]["hd95_mm"] = float("nan")
    html = render_html(build_payload(c), TEMPLATE)
    assert "/*__PAYLOAD__*/null" not in html
    start = html.index("const P = ") + len("const P = ")
    obj = json.JSONDecoder(parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    data, _ = obj.raw_decode(html[start:])  # raises on NaN/Infinity tokens
    assert data["metrics"]["ET"]["hd95_mm"] is None
