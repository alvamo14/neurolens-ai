"""Choose inference options on the VALIDATION split only (never on test).

Grid: flip test-time augmentation x ET/TC/WT hierarchy x minimum ET size. Selection rule,
fixed before running: highest mean ``dice_all`` over WT/TC/ET (empty-mask convention, so false
ET on ET-free patients is penalised); a candidate must beat the baseline (no TTA, no
post-processing) by at least ``min_gain`` or the baseline is kept.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from neurolens.config import load_config
from neurolens.dataset import discover_patients, load_splits, select
from neurolens.inference import binarize, flip_passes, postprocess_mask
from neurolens.metrics import dice_score
from neurolens.model import build_model, load_weights
from neurolens.transforms import eval_transforms

REGIONS = ("WT", "TC", "ET")
BASELINE = {"tta_flips": False, "enforce_hierarchy": False, "et_min_voxels": 0}


def grid(et_sizes: tuple[int, ...] = (0, 200, 500, 1000)) -> list[dict[str, Any]]:
    """All candidate option sets, baseline first."""
    cands = [
        {"tta_flips": t, "enforce_hierarchy": h, "et_min_voxels": m}
        for t, h, m in itertools.product((False, True), (False, True), et_sizes)
    ]
    cands.sort(key=lambda c: c != BASELINE)
    return cands


def key(c: dict[str, Any]) -> str:
    """Stable string id for an option set."""
    tta, hier, et = int(c["tta_flips"]), int(c["enforce_hierarchy"]), c["et_min_voxels"]
    return f"tta={tta},hier={hier},et_min={et}"


def select_best(
    scores: dict[str, float], baseline: str, min_gain: float = 0.002
) -> tuple[str, bool]:
    """Pick the best key by score; keep the baseline unless the gain is >= ``min_gain``."""
    best = max(scores, key=lambda k: (scores[k], k == baseline))
    if best != baseline and scores[best] - scores[baseline] < min_gain:
        return baseline, False
    return best, best != baseline


def run_sweep(
    cfg: dict[str, Any],
    device: str | None = None,
    min_gain: float = 0.002,
    et_sizes: tuple[int, ...] = (0, 200, 500, 1000),
) -> dict:
    """Evaluate every candidate on the validation patients (Dice only, for speed)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    records = discover_patients(cfg["paths"]["data_root"], cfg["data"]["modalities"])
    val = select(records, load_splits(cfg["paths"]["splits_file"])["val"])
    model = build_model(cfg).to(device)
    load_weights(model, cfg["paths"]["weights_file"], device)
    tfm = eval_transforms(cfg["data"]["modalities"])
    inf = cfg["inference"]
    cands = grid(et_sizes)
    dice: dict[str, list[list[float]]] = {key(c): [] for c in cands}

    for i, rec in enumerate(val, 1):
        data = tfm(rec)
        gt = (torch.as_tensor(data["label"]).numpy() > 0.5).astype(np.uint8)
        runs = flip_passes(
            model, torch.as_tensor(data["image"]), inf["roi_size"], inf["sw_batch_size"],
            inf["overlap"], device, amp=device == "cuda",
        )
        probs = {False: runs[0], True: torch.stack(runs).mean(dim=0)}
        for c in cands:
            pred = postprocess_mask(
                binarize(probs[c["tta_flips"]], inf["threshold"]),
                hierarchy=c["enforce_hierarchy"],
                et_min_voxels=c["et_min_voxels"],
            )
            dice[key(c)].append([dice_score(pred[r], gt[r]) for r in range(3)])
        print(f"[{i}/{len(val)}] {rec['id']}", flush=True)

    table = []
    for c in cands:
        d = np.array(dice[key(c)])
        table.append({
            **c, "key": key(c),
            **{f"dice_all_{r}": float(d[:, j].mean()) for j, r in enumerate(REGIONS)},
            "dice_all_mean": float(d.mean()),
        })
    scores = {t["key"]: t["dice_all_mean"] for t in table}
    chosen, changed = select_best(scores, key(BASELINE), min_gain)
    return {
        "split": "val",
        "n_patients": len(val),
        "selection_rule": (
            f"max mean dice_all over WT/TC/ET; keep baseline unless gain >= {min_gain}"
        ),
        "baseline": key(BASELINE),
        "selected": chosen,
        "selected_options": next(t for t in table if t["key"] == chosen),
        "changed_from_baseline": changed,
        "table": sorted(table, key=lambda t: -t["dice_all_mean"]),
    }


def main() -> None:
    """CLI: ``python -m neurolens.sweep [--config PATH] [--out PATH]``."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="reports/val_sweep.json")
    ap.add_argument("--et-sizes", default="0,200,500,1000", help="comma-separated ET minimums")
    args = ap.parse_args()
    sizes = tuple(int(x) for x in args.et_sizes.split(","))
    res = run_sweep(load_config(args.config), et_sizes=sizes)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2, allow_nan=False), encoding="utf-8")
    top = res["table"][0]
    print(f"selected: {res['selected']} (val mean dice_all {top['dice_all_mean']:.4f})")
    assert math.isfinite(top["dice_all_mean"])


if __name__ == "__main__":
    main()
