from __future__ import annotations

import numpy as np
from skimage.color import deltaE_ciede2000, deltaE_cie76

from .config import Config
from .models import TileDescriptor


def _delta_e(
    lab1: tuple[float, float, float],
    lab2: tuple[float, float, float],
    metric: str,
) -> float:
    """Compute Delta E between two Lab tuples using the specified metric."""
    a = np.array([[lab1]], dtype=np.float64)
    b = np.array([[lab2]], dtype=np.float64)
    if metric == "ciede2000":
        return float(deltaE_ciede2000(a, b)[0, 0])
    return float(deltaE_cie76(a, b)[0, 0])


def tile_distance(
    desc1: TileDescriptor,
    desc2: TileDescriptor,
    config: Config | None = None,
) -> float:
    """
    Compute the weighted composite Delta E distance between two tile descriptors.

    D = 0.40 * ΔE(overall) + 0.15 * ΔE(P1) + 0.15 * ΔE(P2)
                            + 0.15 * ΔE(P3) + 0.15 * ΔE(P4)
    """
    if config is None:
        config = Config()

    metric = config.distance_metric
    wo = config.weight_overall
    wp = config.weight_patch

    return (
        wo * _delta_e(desc1.overall, desc2.overall, metric)
        + wp * _delta_e(desc1.p1, desc2.p1, metric)
        + wp * _delta_e(desc1.p2, desc2.p2, metric)
        + wp * _delta_e(desc1.p3, desc2.p3, metric)
        + wp * _delta_e(desc1.p4, desc2.p4, metric)
    )


def build_distance_matrix(
    descriptors: dict[int, TileDescriptor],
    config: Config | None = None,
) -> tuple[np.ndarray, list[int]]:
    """
    Build a symmetric pairwise distance matrix for all tiles.

    Returns (matrix, tile_indices) where tile_indices[i] is the tile number
    corresponding to row/column i in the matrix.
    """
    if config is None:
        config = Config()

    indices = sorted(descriptors.keys())
    n = len(indices)
    matrix = np.zeros((n, n), dtype=np.float64)

    for i, idx_i in enumerate(indices):
        for j in range(i + 1, n):
            idx_j = indices[j]
            d = tile_distance(descriptors[idx_i], descriptors[idx_j], config)
            matrix[i, j] = d
            matrix[j, i] = d

    return matrix, indices
