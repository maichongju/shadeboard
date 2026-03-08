from __future__ import annotations

import numpy as np
from skimage.color import rgb2lab

from .config import Config
from .models import TileDescriptor


def patch_to_lab_median(patch: np.ndarray) -> tuple[float, float, float]:
    """
    Convert a BGR patch to CIELAB and return the per-channel median.

    The median is used (rather than the mean) to be robust against outlier
    pixels such as small stains or specular highlights.
    """
    # OpenCV images are BGR; convert to RGB for skimage
    rgb = patch[:, :, ::-1].astype(np.float64) / 255.0
    lab = rgb2lab(rgb)
    median = np.median(lab.reshape(-1, 3), axis=0)
    return (float(median[0]), float(median[1]), float(median[2]))


def compute_tile_descriptor(
    patches: list[np.ndarray], config: Config | None = None
) -> TileDescriptor:
    """
    Compute a TileDescriptor from the four quadrant patches of one tile.

    Each patch contributes a median Lab value. The overall colour is the mean
    of the four patch medians.
    """
    patch_labs = [patch_to_lab_median(p) for p in patches]
    overall = tuple(
        float(np.mean([pl[i] for pl in patch_labs])) for i in range(3)
    )
    return TileDescriptor(
        overall=overall,
        p1=patch_labs[0],
        p2=patch_labs[1],
        p3=patch_labs[2],
        p4=patch_labs[3],
    )
