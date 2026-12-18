"""One-shot evaluation on the held-out test split -> ``reports/metrics.json``."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch

from neurolens.config import load_config
from neurolens.dataset import discover_patients, load_splits, select
from neurolens.inference import predict_case
from neurolens.metrics import aggregate, region_metrics
from neurolens.model import build_model, load_weights
from neurolens.transforms import eval_transforms


def evaluate(cfg: dict[str, Any], device: str | None = None) -> dict[str, Any]:
    """Evaluate the saved weights on the test split and return the full report dict."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    regions = cfg["data"]["regions"]
    records = discover_patients(cfg["paths"]["data_root"], cfg["data"]["modalities"])
    splits = load_splits(cfg["paths"]["splits_file"])
    test = select(records, splits["test"])

    model = build_model(cfg).to(device)
    weights_meta = load_weights(model, cfg["paths"]["weights_file"], device)
    tfm = eval_transforms(cfg["data"]["modalities"])

    per_patient: dict[str, dict[str, Any]] = {}
    t0 = time.time()
    for i, rec in enumerate(test, 1):
        out = predict_case(model, rec, tfm, cfg["inference"], device, amp=device == "cuda")
        per_patient[rec["id"]] = region_metrics(out["pred"], out["gt"], out["spacing"], regions)
        print(f"[{i}/{len(test)}] {rec['id']}", flush=True)

    ev = cfg["eval"]
    return {
        "n_test_patients": len(test),
        "regions": regions,
        "seed": cfg["seed"],
        "weights_meta": weights_meta,
        "inference": cfg["inference"],
        "conventions": (
            "dice_present/hd95_present use patients with non-empty ground truth; "
            "dice_all uses Dice=1 when both masks are empty. HD95 is NaN (excluded) if exactly "
            "one mask is empty."
        ),
        "summary": aggregate(
            per_patient, regions, ev["bootstrap_resamples"], ev["ci"], cfg["seed"]
        ),
        "per_patient": per_patient,
        "elapsed_s": round(time.time() - t0, 1),
    }


def main() -> None:
    """CLI: ``python -m neurolens.evaluate [--config PATH] [--force]``."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--force", action="store_true", help="overwrite an existing metrics.json")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out_path = Path(cfg["paths"]["metrics_file"])
    if out_path.exists() and not args.force:
        sys.exit(
            f"{out_path} already exists. The test set is evaluated once; "
            "pass --force only if you are sure (and document why)."
        )
    report = evaluate(cfg)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_clean(report), indent=2, allow_nan=False), encoding="utf-8")
    print(f"Wrote {out_path}")


def _clean(obj: Any) -> Any:
    """Make ``obj`` strict-JSON safe: NaN/inf -> None, numpy scalars -> Python."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_clean(v) for v in obj]
    if hasattr(obj, "item"):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


if __name__ == "__main__":
    main()
