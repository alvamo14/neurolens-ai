"""BraTS discovery and reproducible patient-level splits."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

Record = dict[str, Any]


def _find_file(folder: Path, token: str) -> Path | None:
    """Return the NIfTI in ``folder`` whose name ends with ``_<token>.nii[.gz]``."""
    for ext in (".nii.gz", ".nii"):
        hits = sorted(folder.glob(f"*_{token}{ext}"))
        if hits:
            return hits[0]
    return None


def _find_seg(folder: Path) -> Path | None:
    """Find the segmentation. Handles the BraTS2020 patient 355 quirk (``*_Segm.nii``)."""
    for token in ("seg", "Segm"):
        found = _find_file(folder, token)
        if found is not None:
            return found
    return None


def discover_patients(
    root: str | Path,
    modalities: tuple[str, ...] | list[str] = ("flair", "t1ce", "t1", "t2"),
    require_label: bool = True,
) -> list[Record]:
    """Scan ``root`` recursively; every folder with all modalities is one patient.

    Returns records ``{"id", <modality>: path, ..., "label": path}`` sorted by id.
    Incomplete patients are skipped, never silently half-loaded.
    """
    root = Path(root)
    records: list[Record] = []
    folders = {p.parent for p in root.rglob("*") if p.name.endswith((".nii", ".nii.gz"))}
    for folder in sorted(folders):
        rec: Record = {"id": folder.name}
        paths = {m: _find_file(folder, m) for m in modalities}
        if any(p is None for p in paths.values()):
            continue
        rec.update({m: str(p) for m, p in paths.items()})
        seg = _find_seg(folder)
        if seg is not None:
            rec["label"] = str(seg)
        elif require_label:
            continue
        records.append(rec)
    ids = [r["id"] for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate patient ids found: patient folders must be unique.")
    return sorted(records, key=lambda r: r["id"])


def make_splits(
    patient_ids: list[str],
    ratios: dict[str, float],
    seed: int,
) -> dict[str, list[str]]:
    """Patient-level train/val/test split, deterministic for a given ``seed``.

    Ids are sorted before shuffling so the result does not depend on filesystem order.
    """
    total = sum(ratios.values())
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1, got {total}")
    ids = sorted(set(patient_ids))
    random.Random(seed).shuffle(ids)
    n = len(ids)
    n_train = round(n * ratios["train"])
    n_val = round(n * ratios["val"])
    return {
        "train": sorted(ids[:n_train]),
        "val": sorted(ids[n_train : n_train + n_val]),
        "test": sorted(ids[n_train + n_val :]),
    }


def save_splits(splits: dict[str, list[str]], path: str | Path, seed: int) -> None:
    """Write splits (plus the seed that produced them) as JSON."""
    out = {"seed": seed, **splits, "counts": {k: len(v) for k, v in splits.items()}}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(out, indent=2), encoding="utf-8")


def load_splits(path: str | Path) -> dict[str, list[str]]:
    """Read splits written by :func:`save_splits`."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: data[k] for k in ("train", "val", "test")}


def select(records: list[Record], ids: list[str]) -> list[Record]:
    """Filter ``records`` to ``ids`` preserving the order of ``ids``."""
    by_id = {r["id"]: r for r in records}
    return [by_id[i] for i in ids]
