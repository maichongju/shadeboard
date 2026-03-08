from __future__ import annotations

import numpy as np
from sklearn.cluster import DBSCAN

from .config import Config
from .models import TileDescriptor, TileGroup


def cluster_tiles(
    distance_matrix: np.ndarray,
    tile_indices: list[int],
    descriptors: dict[int, TileDescriptor],
    config: Config | None = None,
) -> list[TileGroup]:
    """
    Cluster tiles using DBSCAN on a precomputed distance matrix.

    DBSCAN is chosen because:
    - No need to specify K in advance
    - Natively marks outliers as group_id=-1

    Returns a list of TileGroup sorted by group_id.
    """
    if config is None:
        config = Config()

    labels: np.ndarray = DBSCAN(
        eps=config.dbscan_eps,
        min_samples=config.dbscan_min_samples,
        metric="precomputed",
    ).fit_predict(distance_matrix)

    groups: dict[int, list[int]] = {}
    for i, label in enumerate(labels):
        groups.setdefault(int(label), []).append(tile_indices[i])

    result: list[TileGroup] = []
    for group_id, tiles in sorted(groups.items()):
        lab_values = [descriptors[t].overall for t in tiles]
        rep_color = tuple(
            float(np.mean([v[i] for v in lab_values])) for i in range(3)
        )
        result.append(
            TileGroup(
                group_id=group_id,
                tiles=sorted(tiles),
                representative_color=rep_color,
            )
        )

    return result
