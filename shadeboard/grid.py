from __future__ import annotations

import numpy as np

from .config import Config


def grid_edges(length: int, divisions: int) -> np.ndarray:
    """
    Return integer pixel boundaries that span the full axis length.

    Using evenly spaced edges instead of floor-division keeps the final row and
    column aligned to the actual board edge when the warped size is not exactly
    divisible by the configured grid dimensions.
    """
    return np.linspace(0, length, divisions + 1, dtype=int)


def extract_grid(
    warped: np.ndarray, config: Config | None = None
) -> list[tuple[int, int, int, int, int]]:
    """
    Divide the warped board into equal tile slots.

    Returns a list of (tile_index, x, y, w, h) tuples.
    tile_index is 1-based, row-major (left-to-right, top-to-bottom).
    """
    if config is None:
        config = Config()

    H, W = warped.shape[:2]
    rows = config.grid_rows
    cols = config.grid_cols

    y_edges = grid_edges(H, rows)
    x_edges = grid_edges(W, cols)

    slots: list[tuple[int, int, int, int, int]] = []
    for r in range(rows):
        for c in range(cols):
            tile_idx = r * cols + c + 1
            x0 = int(x_edges[c])
            x1 = int(x_edges[c + 1])
            y0 = int(y_edges[r])
            y1 = int(y_edges[r + 1])
            slots.append((tile_idx, x0, y0, x1 - x0, y1 - y0))

    return slots
