"""MONAI pipelines (train / val / test / inference) and GPU-side augmentation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from monai import transforms as T

REGION_ORDER = ("WT", "TC", "ET")


def brats_labels_to_regions(seg: torch.Tensor) -> torch.Tensor:
    """Map BraTS labels {1,2,4} to overlapping channels [WT, TC, ET] (float32).

    WT = {1,2,4}, TC = {1,4}, ET = {4}. Input ``(1, ...)`` or ``(...)``; output ``(3, ...)``.
    """
    if seg.ndim > 0 and seg.shape[0] == 1:
        seg = seg[0]
    wt = (seg == 1) | (seg == 2) | (seg == 4)
    tc = (seg == 1) | (seg == 4)
    et = seg == 4
    return torch.stack([wt, tc, et], dim=0).float()


class BratsRegionsd(T.MapTransform):
    """Dictionary transform wrapping :func:`brats_labels_to_regions`."""

    def __init__(self, keys: Sequence[str]) -> None:
        super().__init__(keys)

    def __call__(self, data: Mapping[str, Any]) -> dict[str, Any]:
        d = dict(data)
        for key in self.keys:
            d[key] = brats_labels_to_regions(torch.as_tensor(d[key]))
        return d


def _base(modalities: Sequence[str], with_label: bool) -> list[Any]:
    keys = list(modalities)
    all_keys = [*keys, "label"] if with_label else keys
    steps: list[Any] = [
        T.LoadImaged(keys=all_keys, image_only=False),
        T.EnsureChannelFirstd(keys=all_keys),
        T.Orientationd(keys=all_keys, axcodes="RAS"),
        T.ConcatItemsd(keys=keys, name="image", dim=0),
        T.DeleteItemsd(keys=keys),
    ]
    if with_label:
        steps.append(BratsRegionsd(keys=["label"]))
    steps.append(T.NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True))
    return steps


def train_transforms(
    modalities: Sequence[str], roi_size: Sequence[int], num_samples: int
) -> T.Compose:
    """CPU part of the training pipeline: load, normalise, balanced random patch crop.

    Random augmentation is applied later on the GPU (see :class:`GPUAugment`).
    The crop is guided by a WT mask so "positive" patches centre on any tumor tissue.
    """
    steps = _base(modalities, with_label=True)
    steps += [
        T.CropForegroundd(keys=["image", "label"], source_key="image", allow_smaller=True),
        T.CopyItemsd(keys="label", times=1, names="guide"),
        T.Lambdad(keys="guide", func=lambda x: x[:1]),
        T.SpatialPadd(keys=["image", "label", "guide"], spatial_size=list(roi_size)),
        T.RandCropByPosNegLabeld(
            keys=["image", "label"],
            label_key="guide",
            spatial_size=list(roi_size),
            pos=1.0,
            neg=1.0,
            num_samples=num_samples,
            image_key="image",
            image_threshold=0.0,
        ),
        T.DeleteItemsd(keys="guide"),
        T.EnsureTyped(keys=["image", "label"], track_meta=False),
    ]
    return T.Compose(steps)


def eval_transforms(modalities: Sequence[str]) -> T.Compose:
    """Validation / test pipeline: full volume, no randomness, keeps metadata for spacing."""
    steps = _base(modalities, with_label=True)
    steps.append(T.EnsureTyped(keys=["image", "label"], track_meta=True))
    return T.Compose(steps)


def inference_transforms(modalities: Sequence[str]) -> T.Compose:
    """Inference pipeline for unlabeled cases (no ground truth required)."""
    steps = _base(modalities, with_label=False)
    steps.append(T.EnsureTyped(keys=["image"], track_meta=True))
    return T.Compose(steps)


class GPUAugment:
    """Per-sample random augmentation applied on a batch already on the device.

    Flips along each spatial axis, intensity scale/shift (per channel) and Gaussian noise.
    Flips are applied jointly to image and label. Everything is pure torch, so it runs on GPU.
    """

    def __init__(
        self,
        flip_prob: float = 0.5,
        scale_intensity: float = 0.1,
        shift_intensity: float = 0.1,
        noise_std: float = 0.02,
    ) -> None:
        self.flip_prob = flip_prob
        self.scale = scale_intensity
        self.shift = shift_intensity
        self.noise_std = noise_std

    def __call__(
        self, image: torch.Tensor, label: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Augment ``image`` ``(B, C, D, H, W)`` and ``label`` ``(B, R, D, H, W)``."""
        out_i, out_l = [], []
        for img, lab in zip(image, label, strict=True):
            for axis in (1, 2, 3):
                if torch.rand(1).item() < self.flip_prob:
                    img, lab = img.flip(axis), lab.flip(axis)
            c = img.shape[0]
            if self.scale > 0:
                factor = 1.0 + (torch.rand(c, 1, 1, 1, device=img.device) * 2 - 1) * self.scale
                img = img * factor
            if self.shift > 0:
                img = img + (torch.rand(c, 1, 1, 1, device=img.device) * 2 - 1) * self.shift
            if self.noise_std > 0:
                img = img + torch.randn_like(img) * self.noise_std
            out_i.append(img)
            out_l.append(lab)
        return torch.stack(out_i), torch.stack(out_l)
