"""Build the lightweight ``.npz`` demo cases used by the dashboard.

Real cases: pick test patients stratified by tumor size (no cherry-picking), predict on the
FULL volume, compute metrics on the full volume, then crop around GT U prediction (+ margin)
and store as float16. The crop is only for display; stored metrics are full-volume.

This module is importable without torch (the app uses :func:`load_sample`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from neurolens.metrics import region_metrics

REGIONS = ("WT", "TC", "ET")
UNC_SCALE = 0.25  # flip-ensemble std that maps to the maximum stored value (255)


def save_sample(path: str | Path, arrays: dict[str, np.ndarray], meta: dict[str, Any]) -> None:
    """Write a compressed ``.npz``. ``image`` is stored as float16, masks as uint8."""
    payload: dict[str, Any] = {
        "image": arrays["image"].astype(np.float16),
        "gt": arrays["gt"].astype(np.uint8),
        "pred": arrays["pred"].astype(np.uint8),
        "meta_json": np.array(json.dumps(meta)),
    }
    if arrays.get("unc") is not None:
        payload["unc"] = arrays["unc"].astype(np.uint8)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)


def load_sample(path: str | Path) -> dict[str, Any]:
    """Load a sample ``.npz`` (no pickle).

    ``image`` is float32, masks bool, ``unc`` uint8 in [0, 255] (or ``None`` for older files),
    ``meta`` a dict.
    """
    with np.load(path, allow_pickle=False) as z:
        return {
            "image": z["image"].astype(np.float32),
            "gt": z["gt"].astype(bool),
            "pred": z["pred"].astype(bool),
            "unc": z["unc"] if "unc" in z.files else None,
            "meta": json.loads(str(z["meta_json"])),
        }


def bbox_slices(mask: np.ndarray, margin: int, min_size: int = 64) -> tuple[slice, slice, slice]:
    """Bounding box of ``mask`` ``(X, Y, Z)`` padded by ``margin`` (at least ``min_size``)."""
    if not mask.any():
        return tuple(slice(0, min(s, min_size)) for s in mask.shape)  # type: ignore[return-value]
    coords = np.argwhere(mask)
    lo, hi = coords.min(0), coords.max(0) + 1
    out = []
    for ax, size in enumerate(mask.shape):
        a, b = int(lo[ax]) - margin, int(hi[ax]) + margin
        if b - a < min_size:
            c = (a + b) // 2
            a, b = c - min_size // 2, c + min_size // 2
        a, b = max(0, a), min(size, b)
        out.append(slice(a, b))
    return tuple(out)  # type: ignore[return-value]


def pick_stratified(sizes: dict[str, float], n: int) -> list[str]:
    """Pick ``n`` ids spread evenly over the sorted tumor-size distribution (deterministic)."""
    ordered = sorted(sizes, key=lambda k: (sizes[k], k))
    if n >= len(ordered):
        return ordered
    idx = np.linspace(0, len(ordered) - 1, n).round().astype(int)
    return [ordered[i] for i in dict.fromkeys(idx.tolist())]


def make_synthetic_case(
    shape: tuple[int, int, int] = (96, 112, 88), seed: int = 0
) -> dict[str, Any]:
    """Synthetic phantom (ellipsoids) for UI demos/tests. NOT real data, flagged in ``meta``."""
    rng = np.random.default_rng(seed)
    grid = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij"), 0).astype(float)
    centre = np.array(shape, dtype=float)[:, None, None, None] / 2

    def ball(radius: float, shift: float = 0.0) -> np.ndarray:
        d = ((grid - centre - shift) / np.array(shape, dtype=float)[:, None, None, None]) ** 2
        return (d.sum(0) < (radius / 100.0) ** 2) if radius else np.zeros(shape, bool)

    brain = ball(48)
    wt, tc, et = ball(20, 4), ball(12, 4), ball(6, 4)
    gt = np.stack([wt, tc, et]).astype(np.uint8)
    pred = np.stack([ball(19, 5), ball(12.5, 4), ball(5, 5)]).astype(np.uint8)
    image = np.stack(
        [brain * (0.5 + 0.8 * w) + rng.normal(0, 0.03, shape) * brain for w in (wt, tc, et, wt)]
    ).astype(np.float32)
    meta = {"case_id": "synthetic_demo", "synthetic": True, "spacing": [1.0, 1.0, 1.0],
            "modalities": ["flair", "t1ce", "t1", "t2"], "regions": list(REGIONS)}
    meta["metrics"] = region_metrics(pred, gt, (1.0, 1.0, 1.0), REGIONS)
    meta["unc_scale"] = UNC_SCALE
    unc = np.stack([_boundary_haze(p.astype(bool)) for p in pred])
    return {"image": image, "gt": gt, "pred": pred, "unc": unc, "meta": meta}


def _boundary_haze(mask: np.ndarray) -> np.ndarray:
    """Synthetic uncertainty: high near the mask boundary, fading with distance (uint8)."""
    from scipy import ndimage

    d = ndimage.distance_transform_edt(mask) + ndimage.distance_transform_edt(~mask)
    return (np.exp(-((d - 1.0) ** 2) / 8.0) * 255).astype(np.uint8)


def build_samples(cfg: dict[str, Any], device: str | None = None) -> list[Path]:
    """Predict, pick stratified test cases, crop, and write ``data/sample/*.npz``."""
    import torch

    from neurolens.dataset import discover_patients, load_splits, select
    from neurolens.inference import predict_case
    from neurolens.model import build_model, load_weights
    from neurolens.transforms import eval_transforms

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    regions = cfg["data"]["regions"]
    records = discover_patients(cfg["paths"]["data_root"], cfg["data"]["modalities"])
    test = select(records, load_splits(cfg["paths"]["splits_file"])["test"])
    model = build_model(cfg).to(device)
    load_weights(model, cfg["paths"]["weights_file"], device)
    tfm = eval_transforms(cfg["data"]["modalities"])

    # Pass 1: cheap tumor-size estimate from GT only to stratify the selection.
    sizes: dict[str, float] = {}
    for rec in test:
        gt = tfm(rec)["label"]
        sizes[rec["id"]] = float(np.asarray(gt[0]).sum())
    chosen = pick_stratified(sizes, cfg["samples"]["n_cases"])

    out_paths: list[Path] = []
    for rec in select(test, chosen):
        out = predict_case(
            model, rec, tfm, cfg["inference"], device, amp=device == "cuda", uncertainty=True
        )
        out["unc"] = (np.clip(out["unc"] / UNC_SCALE, 0, 1) * 255).round().astype(np.uint8)
        metrics = region_metrics(out["pred"], out["gt"], out["spacing"], regions)
        union = (out["gt"].any(0)) | (out["pred"].any(0))
        sl = bbox_slices(union, cfg["samples"]["crop_margin"])
        meta = {
            "case_id": rec["id"],
            "synthetic": False,
            "spacing": list(out["spacing"]),
            "modalities": cfg["data"]["modalities"],
            "regions": regions,
            "metrics": metrics,
            "crop": [[s.start, s.stop] for s in sl],
            "unc_scale": UNC_SCALE,
        }
        arrays = {k: out[k][(slice(None), *sl)] for k in ("image", "gt", "pred", "unc")}
        path = Path(cfg["paths"]["samples_dir"]) / f"{rec['id']}.npz"
        save_sample(path, arrays, meta)
        out_paths.append(path)
        print(f"saved {path} ({path.stat().st_size / 1e6:.1f} MB)")
    return out_paths


def main() -> None:
    """CLI: ``python -m neurolens.samples [--config PATH] [--synthetic]``."""
    from neurolens.config import load_config

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--synthetic", action="store_true", help="write one synthetic UI demo case")
    ap.add_argument("--out", default=None, help="output dir for --synthetic")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.synthetic:
        case = make_synthetic_case()
        out = Path(args.out or cfg["paths"]["samples_dir"]) / "synthetic_demo.npz"
        save_sample(out, case, case["meta"])
        print(f"saved {out}")
    else:
        build_samples(cfg)


if __name__ == "__main__":
    main()
