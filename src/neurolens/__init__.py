"""NeuroLens-AI: 3D brain tumor segmentation on BraTS MRI."""

__version__ = "0.1.0"

REGIONS: tuple[str, ...] = ("WT", "TC", "ET")
MODALITIES: tuple[str, ...] = ("flair", "t1ce", "t1", "t2")
