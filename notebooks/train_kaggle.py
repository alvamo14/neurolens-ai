"""Self-contained BraTS training script for a Kaggle GPU T4 (paste into one notebook cell).

Attach a BraTS 2020/2021 dataset to the notebook, enable GPU T4 and run this file.
Outputs (under /kaggle/working): reports/splits.json, reports/training_log.json,
reports/training_curves.png, models/segresnet_best_fp16.pt, models/last.pt (resume point).
It mirrors src/neurolens so that ``python -m neurolens.evaluate`` can reuse the outputs.
"""

from __future__ import annotations

import copy
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

try:
    import monai
    import nibabel  # noqa: F401
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "monai", "nibabel"])
    import monai
    import nibabel  # noqa: F401

import numpy as np
import torch
from monai import transforms as T
from monai.data import DataLoader, Dataset
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.networks.nets import SegResNet

# ----------------------------------------------------------------------------- config
CFG: dict[str, Any] = {
    "seed": 42,  # initialisation / augmentation / sampling
    "split_seed": 42,  # patient split, kept fixed across training seeds
    "data_root": "/kaggle/input",  # searched recursively for patient folders
    "out_dir": "/kaggle/working",
    "modalities": ["flair", "t1ce", "t1", "t2"],
    "split": {"train": 0.70, "val": 0.15, "test": 0.15},
    "model": {"init_filters": 16, "blocks_down": (1, 2, 2, 4), "blocks_up": (1, 1, 1),
              "dropout_prob": 0.2},
    "roi_size": (128, 128, 128),
    "num_samples": 2,
    "batch_size": 1,
    "epochs": 60,
    "lr": 2e-4,
    "weight_decay": 1e-5,
    "amp": True,
    "num_workers": 4,
    "cache_rate": 0.0,
    "val_interval": 3,
    "val_overlap": 0.25,  # lower than the final inference overlap (0.5) to keep validation fast
    "use_ema": True,
    "ema_decay": 0.999,
    "time_budget_hours": 8.5,
    "aug": {"flip_prob": 0.5, "scale_intensity": 0.1, "shift_intensity": 0.1, "noise_std": 0.02},
    "max_patients": None,  # set e.g. 12 for a quick smoke test
}


# ----------------------------------------------------------------------------- data
def _find(folder: Path, token: str) -> Path | None:
    for ext in (".nii.gz", ".nii"):
        hits = sorted(folder.glob(f"*_{token}{ext}"))
        if hits:
            return hits[0]
    return None


def discover(root: str, modalities: list[str]) -> list[dict[str, str]]:
    """One record per patient folder that has every modality and a segmentation."""
    folders = {p.parent for p in Path(root).rglob("*") if p.name.endswith((".nii", ".nii.gz"))}
    recs = []
    for folder in sorted(folders):
        mods = {m: _find(folder, m) for m in modalities}
        seg = _find(folder, "seg") or _find(folder, "Segm")  # BraTS2020 patient 355 quirk
        if seg is None or any(v is None for v in mods.values()):
            continue
        recs.append({"id": folder.name, **{m: str(p) for m, p in mods.items()}, "label": str(seg)})
    return sorted(recs, key=lambda r: r["id"])


def make_splits(ids: list[str], ratios: dict[str, float], seed: int) -> dict[str, list[str]]:
    ids = sorted(set(ids))
    random.Random(seed).shuffle(ids)
    n_tr, n_va = round(len(ids) * ratios["train"]), round(len(ids) * ratios["val"])
    return {"train": sorted(ids[:n_tr]), "val": sorted(ids[n_tr:n_tr + n_va]),
            "test": sorted(ids[n_tr + n_va:])}


def to_regions(seg: torch.Tensor) -> torch.Tensor:
    """BraTS labels {1,2,4} -> channels [WT, TC, ET]."""
    seg = seg[0] if seg.shape[0] == 1 else seg
    return torch.stack([(seg == 1) | (seg == 2) | (seg == 4), (seg == 1) | (seg == 4),
                        seg == 4]).float()


class Regionsd(T.MapTransform):
    def __call__(self, data):
        d = dict(data)
        for k in self.keys:
            d[k] = to_regions(torch.as_tensor(d[k]))
        return d


def base_steps(mods: list[str]) -> list[Any]:
    keys = [*mods, "label"]
    return [
        T.LoadImaged(keys=keys, image_only=False),
        T.EnsureChannelFirstd(keys=keys),
        T.Orientationd(keys=keys, axcodes="RAS"),
        T.ConcatItemsd(keys=mods, name="image", dim=0),
        T.DeleteItemsd(keys=mods),
        Regionsd(keys=["label"]),
        T.NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
    ]


def train_tf(c: dict[str, Any]) -> T.Compose:
    roi = list(c["roi_size"])
    return T.Compose([
        *base_steps(c["modalities"]),
        T.CropForegroundd(keys=["image", "label"], source_key="image", allow_smaller=True),
        T.CopyItemsd(keys="label", times=1, names="guide"),
        T.Lambdad(keys="guide", func=lambda x: x[:1]),  # WT mask guides pos/neg crops
        T.SpatialPadd(keys=["image", "label", "guide"], spatial_size=roi),
        T.RandCropByPosNegLabeld(keys=["image", "label"], label_key="guide", spatial_size=roi,
                                 pos=1.0, neg=1.0, num_samples=c["num_samples"],
                                 image_key="image", image_threshold=0.0),
        T.DeleteItemsd(keys="guide"),
        T.EnsureTyped(keys=["image", "label"], track_meta=False),
    ])


def val_tf(c: dict[str, Any]) -> T.Compose:
    return T.Compose([*base_steps(c["modalities"]),
                      T.EnsureTyped(keys=["image", "label"], track_meta=False)])


def gpu_augment(img: torch.Tensor, lab: torch.Tensor, a: dict[str, float]):
    """Per-sample flips + intensity scale/shift + noise, executed on the GPU."""
    oi, ol = [], []
    for x, y in zip(img, lab, strict=True):
        for ax in (1, 2, 3):
            if random.random() < a["flip_prob"]:
                x, y = x.flip(ax), y.flip(ax)
        c = x.shape[0]
        x = x * (1 + (torch.rand(c, 1, 1, 1, device=x.device) * 2 - 1) * a["scale_intensity"])
        x = x + (torch.rand(c, 1, 1, 1, device=x.device) * 2 - 1) * a["shift_intensity"]
        x = x + torch.randn_like(x) * a["noise_std"]
        oi.append(x)
        ol.append(y)
    return torch.stack(oi), torch.stack(ol)


# ----------------------------------------------------------------------------- model/utils
def build_model(c: dict[str, Any], n_in: int) -> SegResNet:
    m = c["model"]
    return SegResNet(spatial_dims=3, init_filters=m["init_filters"], in_channels=n_in,
                     out_channels=3, dropout_prob=m["dropout_prob"],
                     blocks_down=m["blocks_down"], blocks_up=m["blocks_up"])


@torch.no_grad()
def ema_update(ema: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    for pe, pm in zip(ema.state_dict().values(), model.state_dict().values(), strict=True):
        if pe.dtype.is_floating_point:
            pe.mul_(decay).add_(pm.detach(), alpha=1 - decay)
        else:
            pe.copy_(pm)


def save_fp16(model: torch.nn.Module, path: Path, meta: dict[str, Any]) -> None:
    state = {k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
             for k, v in model.state_dict().items()}
    torch.save({"state_dict": state, "meta": meta}, path)


@torch.no_grad()
def validate(model: torch.nn.Module, loader: DataLoader, c: dict[str, Any], dev: str):
    model.eval()
    metric = DiceMetric(include_background=True, reduction="mean_batch")
    for batch in loader:
        x, y = batch["image"].to(dev), batch["label"].to(dev)
        with torch.autocast(dev, enabled=c["amp"] and dev == "cuda"):
            logits = sliding_window_inference(x, tuple(c["roi_size"]), 2, model,
                                              overlap=c["val_overlap"], mode="gaussian")
        metric(y_pred=(torch.sigmoid(logits.float()) > 0.5).float(), y=y)
    per_region = metric.aggregate().cpu().numpy()  # [WT, TC, ET], NaN-aware
    metric.reset()
    return {"WT": float(per_region[0]), "TC": float(per_region[1]), "ET": float(per_region[2]),
            "mean": float(np.nanmean(per_region))}


def plot_curves(hist: list[dict[str, Any]], path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot([h["epoch"] for h in hist], [h["train_loss"] for h in hist])
    ax[0].set(title="Train loss", xlabel="epoch")
    val = [h for h in hist if "val_dice_mean" in h]
    for k in ("WT", "TC", "ET", "mean"):
        ax[1].plot([h["epoch"] for h in val], [h[f"val_dice_{k}"] for h in val], label=k)
    ax[1].set(title="Validation Dice", xlabel="epoch")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main(c: dict[str, Any] = CFG) -> None:
    t_start = time.time()
    random.seed(c["seed"])
    np.random.seed(c["seed"])
    torch.manual_seed(c["seed"])
    monai.utils.set_determinism(seed=c["seed"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(c["out_dir"])
    (out / "reports").mkdir(parents=True, exist_ok=True)
    (out / "models").mkdir(parents=True, exist_ok=True)

    recs = discover(c["data_root"], c["modalities"])
    if c["max_patients"]:
        recs = recs[: c["max_patients"]]
    assert recs, f"No BraTS patients found under {c['data_root']}"
    splits = make_splits([r["id"] for r in recs], c["split"], c["split_seed"])
    sets = {k: set(v) for k, v in splits.items()}
    assert not (sets["train"] & sets["val"] or sets["train"] & sets["test"]
                or sets["val"] & sets["test"]), "patient leakage between splits"
    (out / "reports" / "splits.json").write_text(json.dumps(
        {"seed": c["split_seed"], **splits,
         "counts": {k: len(v) for k, v in splits.items()}}, indent=2))
    by_id = {r["id"]: r for r in recs}
    print({k: len(v) for k, v in splits.items()}, "device:", dev)

    # The test split is never touched here: only train and val are loaded.
    train_ds = Dataset([by_id[i] for i in splits["train"]], train_tf(c))
    val_ds = Dataset([by_id[i] for i in splits["val"]], val_tf(c))
    pin = dev == "cuda"
    train_dl = DataLoader(train_ds, batch_size=c["batch_size"], shuffle=True,
                          num_workers=c["num_workers"], pin_memory=pin,
                          persistent_workers=c["num_workers"] > 0)
    val_dl = DataLoader(val_ds, batch_size=1, num_workers=min(2, c["num_workers"]), pin_memory=pin)

    model = build_model(c, len(c["modalities"])).to(dev)
    ema = copy.deepcopy(model).eval() if c["use_ema"] else None
    loss_fn = DiceCELoss(sigmoid=True, to_onehot_y=False, squared_pred=True,
                         lambda_dice=1.0, lambda_ce=1.0)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=c["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=c["amp"] and dev == "cuda")

    hist: list[dict[str, Any]] = []
    best, start_epoch = -1.0, 0
    last = out / "models" / "last.pt"
    if last.exists():  # resume after a Kaggle session restart
        ck = torch.load(last, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        if ema is not None and ck.get("ema"):
            ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        hist, best, start_epoch = ck["hist"], ck["best"], ck["epoch"] + 1
        print(f"Resumed from epoch {start_epoch}")

    for epoch in range(start_epoch, c["epochs"]):
        if (time.time() - t_start) / 3600 > c["time_budget_hours"]:
            print("Time budget reached: stopping (best checkpoint already saved).")
            break
        model.train()
        t0, losses = time.time(), []
        for batch in train_dl:
            x, y = batch["image"].to(dev, non_blocking=True), batch["label"].to(dev)
            x, y = gpu_augment(x, y, c["aug"])
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev, enabled=c["amp"] and dev == "cuda"):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if ema is not None:
                ema_update(ema, model, c["ema_decay"])
            losses.append(loss.item())
        sched.step()
        rec: dict[str, Any] = {"epoch": epoch + 1, "train_loss": float(np.mean(losses)),
                               "lr": sched.get_last_lr()[0], "time_s": round(time.time() - t0, 1)}

        if (epoch + 1) % c["val_interval"] == 0 or epoch + 1 == c["epochs"]:
            res = validate(ema if ema is not None else model, val_dl, c, dev)
            rec.update({f"val_dice_{k}": v for k, v in res.items()})
            if res["mean"] > best:
                best = res["mean"]
                save_fp16(ema if ema is not None else model,
                          out / "models" / "segresnet_best_fp16.pt",
                          {"epoch": epoch + 1, "val_dice_mean": best, "seed": c["seed"],
                           "modalities": c["modalities"], "regions": ["WT", "TC", "ET"],
                           "init_filters": c["model"]["init_filters"], "ema": c["use_ema"]})
                print(f"  new best val_dice_mean={best:.4f}")
        hist.append(rec)
        print(rec, flush=True)

        torch.save({"model": model.state_dict(), "ema": ema.state_dict() if ema else None,
                    "opt": opt.state_dict(), "sched": sched.state_dict(), "hist": hist,
                    "best": best, "epoch": epoch}, last)
        (out / "reports" / "training_log.json").write_text(json.dumps(hist, indent=2))
        plot_curves(hist, out / "reports" / "training_curves.png")

    print(f"Done. Best val_dice_mean = {best:.4f}")
    print("Next: run neurolens.evaluate ONCE on the test split (see docs/TRAINING.md).")


if __name__ == "__main__" or "get_ipython" in globals() or os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
    main()
