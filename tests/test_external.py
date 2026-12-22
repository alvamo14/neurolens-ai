"""External-dataset discovery, label remapping and an end-to-end run on synthetic volumes."""

import nibabel as nib
import numpy as np
import pytest
import torch

from neurolens.external import SUFFIXES, discover, external_transforms, remap_labels


def _write_patient(folder):
    folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for suffix in SUFFIXES.values():
        vol = rng.random((16, 16, 16)).astype(np.float32)
        nib.save(nib.Nifti1Image(vol, np.eye(4)), folder / f"{folder.name}-{suffix}.nii")
    seg = np.zeros((16, 16, 16), np.uint8)
    seg[2:6], seg[6:8], seg[8:9] = 2, 1, 3
    nib.save(nib.Nifti1Image(seg, np.eye(4)), folder / f"{folder.name}-seg.nii")


def test_discover_and_region_mapping(tmp_path):
    _write_patient(tmp_path / "BraTS-SSA-00001-000")
    records = discover(tmp_path)
    assert [r["id"] for r in records] == ["BraTS-SSA-00001-000"]
    label = external_transforms(["flair", "t1ce", "t1", "t2"])(records[0])["label"]
    wt, tc, et = (int(label[i].sum()) for i in range(3))
    assert (wt, tc, et) == (7 * 256, 3 * 256, 256)


def test_remap_rejects_unknown_labels():
    with pytest.raises(ValueError):
        remap_labels(torch.tensor([0, 4]))
