from __future__ import annotations

import cv2
import numpy as np

from .config import Config
from .detection import inner_corner


def correct_perspective(
    image: np.ndarray,
    marker_corners: dict[int, np.ndarray],
    config: Config | None = None,
) -> np.ndarray:
    """
    Apply perspective correction using the four ArUco marker inner corners.

    Marker layout:
        ID=0 (TL) ──────────── ID=1 (TR)
          |                         |
          |      [tile grid]        |
          |                         |
        ID=2 (BL) ──────────── ID=3 (BR)

    Returns the warped board as a (H x W) image on a flat rectangular canvas.
    """
    if config is None:
        config = Config()

    src_points = np.array(
        [
            inner_corner(marker_corners, 0),  # TL
            inner_corner(marker_corners, 1),  # TR
            inner_corner(marker_corners, 2),  # BL
            inner_corner(marker_corners, 3),  # BR
        ],
        dtype=np.float32,
    )

    # Compute natural board dimensions from detected corner positions
    tl, tr, bl, br = src_points
    natural_w = float((np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2)
    natural_h = float((np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2)

    # Scale to fit within configured max, preserving aspect ratio
    scale = min(config.board_output_width / natural_w, config.board_output_height / natural_h)
    W = int(natural_w * scale)
    H = int(natural_h * scale)

    dst_points = np.array(
        [[0, 0], [W, 0], [0, H], [W, H]],
        dtype=np.float32,
    )

    H_matrix, _ = cv2.findHomography(src_points, dst_points, cv2.RANSAC)
    warped = cv2.warpPerspective(image, H_matrix, (W, H))
    return warped
