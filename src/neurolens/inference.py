"""Sliding-window inference and helpers shared by evaluation, samples and the app."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from monai.inferers import sliding_window_inference


@torch.no_grad()
def predict_probabilities(
    model: torch.nn.Module,
    image: torch.Tensor,
    roi_size: tuple[int, int, int] | list[int] = (128, 128, 128),
    sw_batch_size: int = 2,
    overlap: float = 0.5,
    device: str | torch.device = "cpu",
    amp: bool = False,
    tta_flips: bool = False,
) -> torch.Tensor:
    """Region probabilities ``(R, X, Y, Z)`` for one image ``(C, X, Y, Z)`` on CPU.

    Uses Gaussian-weighted sliding windows. With ``tta_flips`` the prediction is averaged
    over the identity and three single-axis flips.
    """
    model.eval()
    x = image.unsqueeze(0).to(device)

    def run(inp: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=torch.device(device).type, enabled=amp):
            logits = sliding_window_inference(
                inp,
                roi_size=tuple(roi_size),
                sw_batch_size=sw_batch_size,
                predictor=model,
                overlap=overlap,
                mode="gaussian",
            )
        return torch.sigmoid(logits.float())

    prob = run(x)
    if tta_flips:
        acc = prob
        for axis in (2, 3, 4):
            acc = acc + run(x.flip(axis)).flip(axis)
        prob = acc / 4.0
    return prob[0].cpu()


def binarize(prob: torch.Tensor | np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Threshold probabilities into a ``uint8`` mask."""
    arr = prob.numpy() if isinstance(prob, torch.Tensor) else np.asarray(prob)
    return (arr > threshold).astype(np.uint8)


def enforce_hierarchy(mask: np.ndarray) -> np.ndarray:
    """Make regions nested: ET subset of TC subset of WT (channels ordered WT, TC, ET)."""
    out = mask.copy()
    out[1] &= out[0]
    out[2] &= out[1]
    return out


def spacing_from_affine(affine: np.ndarray | torch.Tensor) -> tuple[float, float, float]:
    """Voxel size in mm from a 4x4 affine."""
    a = np.asarray(affine, dtype=float)[:3, :3]
    sp = np.sqrt((a**2).sum(axis=0))
    return float(sp[0]), float(sp[1]), float(sp[2])


def predict_case(
    model: torch.nn.Module,
    record: dict[str, Any],
    transform: Any,
    inf_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    amp: bool = False,
) -> dict[str, Any]:
    """Run one patient record through ``transform`` and the model.

    Returns ``image`` (C,X,Y,Z numpy), ``pred`` (R,X,Y,Z uint8), ``gt`` (R,X,Y,Z uint8 or
    ``None``) and ``spacing`` in mm.
    """
    data = transform(record)
    image = data["image"]
    prob = predict_probabilities(
        model,
        torch.as_tensor(image),
        roi_size=inf_cfg["roi_size"],
        sw_batch_size=inf_cfg["sw_batch_size"],
        overlap=inf_cfg["overlap"],
        device=device,
        amp=amp,
        tta_flips=inf_cfg.get("tta_flips", False),
    )
    pred = binarize(prob, inf_cfg["threshold"])
    if inf_cfg.get("enforce_hierarchy", False):
        pred = enforce_hierarchy(pred)
    affine = getattr(image, "affine", torch.eye(4))
    gt = data.get("label")
    return {
        "image": torch.as_tensor(image).numpy(),
        "pred": pred,
        "gt": None if gt is None else (torch.as_tensor(gt).numpy() > 0.5).astype(np.uint8),
        "spacing": spacing_from_affine(affine),
    }
