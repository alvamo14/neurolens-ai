"""External validation on BraTS-Africa (BraTS 2023 naming, enhancing tumour labelled 3)."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from monai import transforms as T

from neurolens.config import load_config
from neurolens.evaluate import _clean
from neurolens.inference import (
    binarize,
    postprocess_mask,
    predict_probabilities,
    spacing_from_affine,
)
from neurolens.metrics import aggregate, region_metrics
from neurolens.model import build_model, load_weights
from neurolens.transforms import eval_transforms

# repo modality name -> BraTS 2023 file suffix
SUFFIXES = {"flair": "t2f", "t1ce": "t1c", "t1": "t1n", "t2": "t2w"}


def discover(root: str | Path) -> list[dict[str, str]]:
    """Find every patient folder under ``root`` with the four modalities and a segmentation."""
    records = []
    for seg in sorted(Path(root).rglob("*-seg.nii*")):
        folder = seg.parent
        paths = {m: sorted(folder.glob(f"*-{s}.nii*")) for m, s in SUFFIXES.items()}
        if any(len(v) != 1 for v in paths.values()):
            raise ValueError(f"Incomplete patient folder: {folder}")
        rec = {"id": folder.name, "label": str(seg)}
        rec.update({m: str(v[0]) for m, v in paths.items()})
        records.append(rec)
    return sorted(records, key=lambda r: r["id"])


def remap_labels(seg: torch.Tensor) -> torch.Tensor:
    """Convert BraTS 2023 labels {1,2,3} to the {1,2,4} convention, rejecting anything else."""
    values = {int(v) for v in torch.unique(torch.as_tensor(seg)).tolist()}
    if not values <= {0, 1, 2, 3}:
        raise ValueError(f"Unexpected label values: {sorted(values)}")
    out = seg.clone()
    out[out == 3] = 4
    return out


def external_transforms(modalities: Sequence[str]) -> T.Compose:
    """The test pipeline with the label remap inserted right after loading."""
    steps = list(eval_transforms(modalities).transforms)
    steps.insert(2, T.Lambdad(keys="label", func=remap_labels))
    return T.Compose(steps)


def evaluate_external(cfg: dict[str, Any], records: list[dict[str, str]],
                      device: str) -> dict[str, Any]:
    """Score ``records`` with and without the ET size filter from a single forward pass."""
    regions = cfg["data"]["regions"]
    inf = cfg["inference"]
    model = build_model(cfg).to(device)
    meta = load_weights(model, cfg["paths"]["weights_file"], device)
    tfm = external_transforms(cfg["data"]["modalities"])
    variants = {"final": inf.get("et_min_voxels", 0), "no_et_filter": 0}
    per: dict[str, dict[str, Any]] = {k: {} for k in variants}

    for i, rec in enumerate(records, 1):
        data = tfm(rec)
        image = data["image"]
        prob = predict_probabilities(
            model, torch.as_tensor(image), roi_size=inf["roi_size"],
            sw_batch_size=inf["sw_batch_size"], overlap=inf["overlap"], device=device,
            amp=device == "cuda", tta_flips=inf.get("tta_flips", False),
        )
        gt = (torch.as_tensor(data["label"]).numpy() > 0.5).astype(np.uint8)
        spacing = spacing_from_affine(image.affine)
        for name, et_min in variants.items():
            pred = postprocess_mask(
                binarize(prob, inf["threshold"]),
                hierarchy=inf.get("enforce_hierarchy", False), et_min_voxels=et_min,
            )
            per[name][rec["id"]] = region_metrics(pred, gt, spacing, regions)
        print(f"[{i}/{len(records)}] {rec['id']}", flush=True)

    ev = cfg["eval"]
    return {
        "dataset": "BraTS-Africa (glioma)",
        "n_patients": len(records),
        "weights_meta": meta,
        "inference": inf,
        "variants": {
            name: {
                "summary": aggregate(rows, regions, ev["bootstrap_resamples"], ev["ci"],
                                     cfg["seed"]),
                "per_patient": rows,
            }
            for name, rows in per.items()
        },
    }


def main() -> None:
    """CLI: ``python -m neurolens.external DATA_ROOT OUT.json [--config PATH]``."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data_root")
    ap.add_argument("out")
    ap.add_argument("--config", default=None)
    ap.add_argument("--expected", type=int, default=95, help="required number of patients")
    args = ap.parse_args()
    cfg = load_config(args.config)
    records = discover(args.data_root)
    if len(records) != args.expected:
        raise SystemExit(f"Expected {args.expected} patients, found {len(records)}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    report = evaluate_external(cfg, records, device)
    Path(args.out).write_text(json.dumps(_clean(report), indent=2, allow_nan=False),
                              encoding="utf-8")


if __name__ == "__main__":
    main()
