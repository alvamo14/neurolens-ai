"""SegResNet builder and fp16/fp32 weight I/O."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from monai.networks.nets import SegResNet


def build_model(cfg: dict[str, Any]) -> SegResNet:
    """Create a 3D SegResNet from the ``model`` section of the config."""
    m = cfg["model"]
    return SegResNet(
        spatial_dims=3,
        init_filters=m["init_filters"],
        in_channels=m["in_channels"],
        out_channels=m["out_channels"],
        dropout_prob=m.get("dropout_prob", 0.0),
        blocks_down=tuple(m["blocks_down"]),
        blocks_up=tuple(m["blocks_up"]),
    )


def save_weights_fp16(
    model: torch.nn.Module, path: str | Path, meta: dict[str, Any] | None = None
) -> None:
    """Save floating-point weights as fp16 (about half the size) plus optional metadata."""
    state = {
        k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()
        for k, v in model.state_dict().items()
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": state, "meta": meta or {}}, path)


def load_weights(
    model: torch.nn.Module, path: str | Path, device: str | torch.device = "cpu"
) -> dict[str, Any]:
    """Load fp16 or fp32 weights into ``model`` (cast to fp32). Returns saved metadata."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    state = ckpt.get("state_dict", ckpt)
    state = {k: v.float() if v.is_floating_point() else v for k, v in state.items()}
    model.load_state_dict(state)
    model.to(device).eval()
    return ckpt.get("meta", {}) if "state_dict" in ckpt else {}
