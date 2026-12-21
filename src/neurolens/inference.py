"""Sliding-window inference and helpers shared by evaluation, samples and the app."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from monai.inferers import sliding_window_inference


def _sw_sigmoid(
    model: torch.nn.Module,
    x: torch.Tensor,
    roi_size: tuple[int, int, int] | list[int],
    sw_batch_size: int,
    overlap: float,
    device: str | torch.device,
    amp: bool,
) -> torch.Tensor:
    """Gaussian sliding-window pass on ``x`` ``(1, C, X, Y, Z)`` returning sigmoid probabilities."""
    with torch.autocast(device_type=torch.device(device).type, enabled=amp):
        logits = sliding_window_inference(
            x,
            roi_size=tuple(roi_size),
            sw_batch_size=sw_batch_size,
            predictor=model,
            overlap=overlap,
            mode="gaussian",
        )
    return torch.sigmoid(logits.float())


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
    prob = _sw_sigmoid(model, x, roi_size, sw_batch_size, overlap, device, amp)
    if tta_flips:
        acc = prob
        for axis in (2, 3, 4):
            acc = acc + _sw_sigmoid(
                model, x.flip(axis), roi_size, sw_batch_size, overlap, device, amp
            ).flip(axis)
        prob = acc / 4.0
    return prob[0].cpu()


@torch.no_grad()
def flip_passes(
    model: torch.nn.Module,
    image: torch.Tensor,
    roi_size: tuple[int, int, int] | list[int] = (128, 128, 128),
    sw_batch_size: int = 2,
    overlap: float = 0.5,
    device: str | torch.device = "cpu",
    amp: bool = False,
) -> list[torch.Tensor]:
    """Four probability maps ``(R, X, Y, Z)``: identity and one flip per spatial axis.

    The flipped passes are flipped back, so all four are aligned with the input.
    """
    model.eval()
    x = image.unsqueeze(0).to(device)
    runs = [_sw_sigmoid(model, x, roi_size, sw_batch_size, overlap, device, amp)[0].cpu()]
    for axis in (2, 3, 4):
        flipped = _sw_sigmoid(model, x.flip(axis), roi_size, sw_batch_size, overlap, device, amp)
        runs.append(flipped.flip(axis)[0].cpu())
    return runs


def predict_with_uncertainty(
    model: torch.nn.Module,
    image: torch.Tensor,
    roi_size: tuple[int, int, int] | list[int] = (128, 128, 128),
    sw_batch_size: int = 2,
    overlap: float = 0.5,
    device: str | torch.device = "cpu",
    amp: bool = False,
    average: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prediction plus a flip-ensemble uncertainty map.

    Returns ``(prob, std)`` both ``(R, X, Y, Z)``. ``std`` is the per-voxel standard
    deviation over the four flip passes (max possible value 0.5). ``prob`` is the un-flipped
    pass, or the mean of the four passes when ``average`` is set (flip test-time augmentation).
    """
    runs = flip_passes(model, image, roi_size, sw_batch_size, overlap, device, amp)
    stack = torch.stack(runs)
    prob = stack.mean(dim=0) if average else runs[0]
    return prob, stack.std(dim=0, unbiased=False)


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


def postprocess_mask(
    mask: np.ndarray, hierarchy: bool = False, et_min_voxels: int = 0
) -> np.ndarray:
    """Optional clean-up of a ``(3, X, Y, Z)`` mask (channels WT, TC, ET).

    ``hierarchy`` nests ET in TC in WT. ``et_min_voxels`` removes ET entirely when fewer voxels
    than that are predicted (tiny ET blobs are more often false positives than real ET).
    """
    out = enforce_hierarchy(mask) if hierarchy else mask.copy()
    if et_min_voxels > 0 and int(out[2].sum()) < et_min_voxels:
        out[2] = 0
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
    uncertainty: bool = False,
) -> dict[str, Any]:
    """Run one patient record through ``transform`` and the model.

    Returns ``image`` (C,X,Y,Z numpy), ``pred`` (R,X,Y,Z uint8), ``gt`` (R,X,Y,Z uint8 or
    ``None``) and ``spacing`` in mm. With ``uncertainty`` it also returns ``unc``
    (R,X,Y,Z float32 std over flip passes); ``pred`` then comes from the un-flipped pass.
    """
    data = transform(record)
    image = data["image"]
    kw = {
        "roi_size": inf_cfg["roi_size"],
        "sw_batch_size": inf_cfg["sw_batch_size"],
        "overlap": inf_cfg["overlap"],
        "device": device,
        "amp": amp,
    }
    unc = None
    tta = inf_cfg.get("tta_flips", False)
    if uncertainty:
        prob, std = predict_with_uncertainty(model, torch.as_tensor(image), average=tta, **kw)
        unc = std.numpy()
    else:
        prob = predict_probabilities(model, torch.as_tensor(image), tta_flips=tta, **kw)
    pred = postprocess_mask(
        binarize(prob, inf_cfg["threshold"]),
        hierarchy=inf_cfg.get("enforce_hierarchy", False),
        et_min_voxels=inf_cfg.get("et_min_voxels", 0),
    )
    affine = getattr(image, "affine", torch.eye(4))
    gt = data.get("label")
    return {
        "image": torch.as_tensor(image).numpy(),
        "unc": unc,
        "pred": pred,
        "gt": None if gt is None else (torch.as_tensor(gt).numpy() > 0.5).astype(np.uint8),
        "spacing": spacing_from_affine(affine),
    }
