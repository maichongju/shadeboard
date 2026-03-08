from __future__ import annotations

import numpy as np

from .config import Config


def get_center_crop(tile_img: np.ndarray, config: Config | None = None) -> np.ndarray:
    """
    Extract the centre region of a tile image.

    Only the centre `center_ratio` fraction (default 60%) is used to avoid
    edge shadows, misalignment, and specular highlights from fabric folds.
    """
    if config is None:
        config = Config()

    ratio = config.center_ratio
    H, W = tile_img.shape[:2]

    margin_y = int(H * (1 - ratio) / 2)
    margin_x = int(W * (1 - ratio) / 2)

    return tile_img[margin_y : H - margin_y, margin_x : W - margin_x]


def get_patches(center_crop: np.ndarray) -> list[np.ndarray]:
    """
    Split the centre crop into four quadrant patches (2x2 grid).

    Returns [P1 (TL), P2 (TR), P3 (BL), P4 (BR)].
    """
    H, W = center_crop.shape[:2]
    mid_y = H // 2
    mid_x = W // 2

    return [
        center_crop[:mid_y, :mid_x],  # P1 top-left
        center_crop[:mid_y, mid_x:],  # P2 top-right
        center_crop[mid_y:, :mid_x],  # P3 bottom-left
        center_crop[mid_y:, mid_x:],  # P4 bottom-right
    ]
