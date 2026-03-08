from __future__ import annotations

import cv2
import numpy as np

from .config import Config
from .models import Result

# Distinct BGR colours for up to 16 cluster groups
_PALETTE = [
    (255, 60, 60),
    (60, 200, 60),
    (60, 60, 255),
    (0, 215, 255),
    (255, 0, 200),
    (0, 165, 255),
    (128, 0, 128),
    (0, 128, 128),
    (180, 105, 255),
    (50, 205, 154),
    (255, 191, 0),
    (0, 100, 255),
    (34, 139, 34),
    (180, 60, 60),
    (100, 149, 237),
    (255, 140, 0),
]
_OUTLIER_COLOR = (150, 150, 150)


def draw_grid(
    warped: np.ndarray,
    config: Config | None = None,
) -> np.ndarray:
    """
    Draw tile slot borders and tile index numbers on the warped board image.

    No clustering is performed — this is purely a geometry preview useful for
    verifying that ArUco detection and perspective correction are working.
    """
    if config is None:
        config = Config()

    out = warped.copy()
    H, W = out.shape[:2]
    rows = config.grid_rows
    cols = config.grid_cols
    tile_h = H // rows
    tile_w = W // cols

    grid_color = (255, 255, 255)
    text_color = (255, 255, 255)

    # Draw grid lines
    for r in range(rows + 1):
        y = r * tile_h
        cv2.line(out, (0, y), (W, y), grid_color, 1, cv2.LINE_AA)
    for c in range(cols + 1):
        x = c * tile_w
        cv2.line(out, (x, 0), (x, H), grid_color, 1, cv2.LINE_AA)

    # Label each tile with its 1-based index
    for r in range(rows):
        for c in range(cols):
            tile_idx = r * cols + c + 1
            x = c * tile_w
            y = r * tile_h
            cv2.putText(
                out,
                str(tile_idx),
                (x + tile_w // 2 - 10, y + tile_h // 2 + 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                text_color,
                2,
                cv2.LINE_AA,
            )

    return out


def draw_grid_overlay(
    image: np.ndarray,
    marker_corners: dict,
    config: Config | None = None,
) -> np.ndarray:
    """
    Draw tile grid overlay on the original (un-warped) image.

    Projects grid lines from warped board space back into the original image
    using the inverse homography, so the full scene is preserved.
    """
    from .detection import inner_corner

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

    tl, tr, bl, br = src_points
    natural_w = float((np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2)
    natural_h = float((np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2)
    scale = min(
        config.board_output_width / natural_w, config.board_output_height / natural_h
    )
    W = int(natural_w * scale)
    H = int(natural_h * scale)

    dst_points = np.array([[0, 0], [W, 0], [0, H], [W, H]], dtype=np.float32)
    H_matrix, _ = cv2.findHomography(src_points, dst_points, cv2.RANSAC)
    H_inv = np.linalg.inv(H_matrix)

    rows = config.grid_rows
    cols = config.grid_cols
    tile_h = H / rows
    tile_w = W / cols

    # Grid intersection points in warped space → map back to original
    pts_warped = np.array(
        [[c * tile_w, r * tile_h] for r in range(rows + 1) for c in range(cols + 1)],
        dtype=np.float32,
    ).reshape(-1, 1, 2)
    pts_orig = cv2.perspectiveTransform(pts_warped, H_inv).reshape(rows + 1, cols + 1, 2)

    out = image.copy()
    grid_color = (255, 255, 255)
    text_color = (255, 255, 255)

    # Horizontal lines
    for r in range(rows + 1):
        for c in range(cols):
            pt1 = tuple(pts_orig[r, c].astype(np.int32))
            pt2 = tuple(pts_orig[r, c + 1].astype(np.int32))
            cv2.line(out, pt1, pt2, grid_color, 2, cv2.LINE_AA)

    # Vertical lines
    for c in range(cols + 1):
        for r in range(rows):
            pt1 = tuple(pts_orig[r, c].astype(np.int32))
            pt2 = tuple(pts_orig[r + 1, c].astype(np.int32))
            cv2.line(out, pt1, pt2, grid_color, 2, cv2.LINE_AA)

    # Tile index labels
    for r in range(rows):
        for c in range(cols):
            tile_idx = r * cols + c + 1
            center_w = np.array(
                [[[(c + 0.5) * tile_w, (r + 0.5) * tile_h]]], dtype=np.float32
            )
            cx, cy = cv2.perspectiveTransform(center_w, H_inv)[0, 0].astype(np.int32)
            cv2.putText(
                out,
                str(tile_idx),
                (cx - 10, cy + 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                text_color,
                2,
                cv2.LINE_AA,
            )

    return out


def annotate_board(
    warped: np.ndarray,
    result: Result,
    config: Config | None = None,
) -> np.ndarray:
    """
    Draw cluster group labels and coloured borders on the warped board image.

    Each tile slot is outlined in its group colour and labelled with its
    group ID. Outlier tiles (group_id=-1) are shown in grey.
    """
    if config is None:
        config = Config()

    annotated = warped.copy()
    H, W = annotated.shape[:2]
    rows = config.grid_rows
    cols = config.grid_cols
    tile_h = H // rows
    tile_w = W // cols

    tile_to_group: dict[int, int] = {
        tile: g.group_id for g in result.groups for tile in g.tiles
    }

    for tile_idx, group_id in tile_to_group.items():
        r = (tile_idx - 1) // cols
        c = (tile_idx - 1) % cols
        x = c * tile_w
        y = r * tile_h

        color = (
            _OUTLIER_COLOR if group_id < 0 else _PALETTE[group_id % len(_PALETTE)]
        )
        label = f"G{group_id}" if group_id >= 0 else "OUT"

        cv2.rectangle(annotated, (x, y), (x + tile_w, y + tile_h), color, 3)
        cv2.putText(
            annotated,
            label,
            (x + tile_w // 4, y + tile_h // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            color,
            2,
            cv2.LINE_AA,
        )

    return annotated
