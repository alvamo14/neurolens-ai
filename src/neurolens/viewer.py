"""Pack a sample case into a compact payload for the browser-side viewer (torch-free)."""

from __future__ import annotations

import base64
import json
import math
import zlib
from pathlib import Path
from typing import Any

import numpy as np

MODALITY_LABELS = {"flair": "FLAIR", "t1ce": "T1ce", "t1": "T1", "t2": "T2"}
REGIONS = ("WT", "TC", "ET")


def _window_u8(vol: np.ndarray, brain: np.ndarray) -> np.ndarray:
    """Scale brain voxels to 1-255 over their 1st-99.5th percentile; 0 is outside the brain.

    Intensities are z-scored, so about half of the brain is negative: the range must come from
    the brain mask and not from ``vol > 0``.
    """
    if not brain.any():
        return np.zeros(vol.shape, np.uint8)
    lo, hi = np.percentile(vol[brain], [1, 99.5])
    scaled = 1 + np.clip((vol - lo) * 254 / max(hi - lo, 1e-6), 0, 254)
    return np.where(brain, scaled, 0).astype(np.uint8)


def _surface_level(anatomy: np.ndarray) -> float:
    """Grey level (0-1) between cortex and CSF: the 15th percentile, a display heuristic."""
    inside = anatomy[anatomy > 0]
    return float(np.percentile(inside, 15)) / 255 if inside.size else 0.5


def _tissue_masks(
    anatomy: np.ndarray, level: float, tumor: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Masks for the 3D view: ``(tissue, solid)``.

    ``tissue`` is the largest connected piece brighter than CSF, plus the tumor (often dark on
    T1). ``solid`` also keeps deep fluid such as the ventricles but drops the thin CSF film
    around the cortex, so a cut through the brain ends at the cortex.
    """
    from scipy import ndimage

    brain = anatomy > 0
    tissue = (anatomy > level * 255) | (tumor & brain)
    labels, n = ndimage.label(tissue)
    if n > 1:
        tissue = labels == np.bincount(labels.ravel())[1:].argmax() + 1
    # border_value=1: the sides of the crop are not the surface of the brain
    deep = ndimage.binary_erosion(
        ndimage.binary_fill_holes(brain), iterations=5, border_value=1
    )
    return tissue, tissue | deep


def _pack_mask(mask: np.ndarray) -> np.ndarray:
    """``(3, X, Y, Z)`` bool -> ``(X, Y, Z)`` uint8 with bit 0=WT, 1=TC, 2=ET."""
    return (mask[0] | (mask[1] << 1) | (mask[2] << 2)).astype(np.uint8)


def _json_safe(obj: Any) -> Any:
    """Replace NaN/inf with ``None`` so the browser's strict JSON parser accepts the data."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def build_payload(sample: dict[str, Any]) -> dict[str, Any]:
    """Build the JSON-serialisable payload consumed by ``app/viewer.html``.

    Binary layout (zlib, then base64), all uint8 in C order over ``(X, Y, Z)``:
    ``image`` (n_mod volumes) | ``gt`` | ``pred`` | ``unc`` (3 volumes, zeros if absent) |
    ``solid`` (3D view: bit 0 = tissue, bit 1 = tissue or deep fluid).
    Images are 0 outside the brain.
    ``gt``/``pred`` hold one bit per region (WT=1, TC=2, ET=4).
    """
    meta = sample["meta"]
    img = sample["image"]
    n_mod, nx, ny, nz = img.shape
    brain = (img != 0).any(0)
    parts = [_window_u8(img[i], brain) for i in range(n_mod)]
    parts.append(_pack_mask(sample["gt"]))
    parts.append(_pack_mask(sample["pred"]))
    unc = sample.get("unc")
    has_unc = unc is not None
    parts.extend(unc[i] if has_unc else np.zeros((nx, ny, nz), np.uint8) for i in range(3))
    mods = list(meta["modalities"])
    anatomy = parts[mods.index("t1") if "t1" in mods else 0]
    surface = _surface_level(anatomy)
    tissue, solid = _tissue_masks(anatomy, surface, sample["gt"][0] | sample["pred"][0])
    parts.append(tissue.astype(np.uint8) | (solid.astype(np.uint8) << 1))
    blob = np.concatenate([p.reshape(-1) for p in parts]).tobytes()
    return {
        "case_id": meta["case_id"],
        "synthetic": bool(meta.get("synthetic", False)),
        "dims": [nx, ny, nz],
        "spacing": meta.get("spacing", [1.0, 1.0, 1.0]),
        "modalities": [MODALITY_LABELS[m] for m in meta["modalities"]],
        "has_uncertainty": has_unc,
        "brain_surface": surface,
        "anatomy_index": mods.index("t1") if "t1" in mods else 0,
        "metrics": _json_safe(meta.get("metrics", {})),
        "data": base64.b64encode(zlib.compress(blob, 6)).decode("ascii"),
    }


def decode_payload(payload: dict[str, Any]) -> np.ndarray:
    """Inverse of the binary packing (used by tests): returns the flat uint8 buffer."""
    return np.frombuffer(zlib.decompress(base64.b64decode(payload["data"])), dtype=np.uint8)


def render_html(payload: dict[str, Any], template: str | Path) -> str:
    """Inject ``payload`` into the viewer template."""
    html = Path(template).read_text(encoding="utf-8")
    return html.replace("/*__PAYLOAD__*/null", json.dumps(payload, allow_nan=False))
