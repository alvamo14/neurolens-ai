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


def _window_u8(vol: np.ndarray) -> np.ndarray:
    """Scale a volume to uint8 using the 1st-99.5th percentile of its non-zero voxels."""
    nz = vol[vol > 0]
    lo, hi = (np.percentile(nz, [1, 99.5]) if nz.size else (0.0, 1.0))
    return (np.clip((vol - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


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
    ``image`` (n_mod volumes) | ``gt`` | ``pred`` | ``unc`` (3 volumes, zeros if absent).
    ``gt``/``pred`` hold one bit per region (WT=1, TC=2, ET=4).
    """
    meta = sample["meta"]
    img = sample["image"]
    n_mod, nx, ny, nz = img.shape
    parts = [_window_u8(img[i]) for i in range(n_mod)]
    parts.append(_pack_mask(sample["gt"]))
    parts.append(_pack_mask(sample["pred"]))
    unc = sample.get("unc")
    has_unc = unc is not None
    parts.extend(unc[i] if has_unc else np.zeros((nx, ny, nz), np.uint8) for i in range(3))
    blob = np.concatenate([p.reshape(-1) for p in parts]).tobytes()
    return {
        "case_id": meta["case_id"],
        "synthetic": bool(meta.get("synthetic", False)),
        "dims": [nx, ny, nz],
        "spacing": meta.get("spacing", [1.0, 1.0, 1.0]),
        "modalities": [MODALITY_LABELS[m] for m in meta["modalities"]],
        "has_uncertainty": has_unc,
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
