"""
shadeboard — cloth tile colour detection and grouping.

Public API
----------
analyze()              Full pipeline: image path → Result
detect_board_and_warp()  Stages 2-3: ArUco detection + perspective warp
extract_grid_and_cluster()  Stages 4-11: grid + colour descriptors + clustering
cluster_tiles()        Stages 9-11: distance matrix + clustering from descriptors

Low-level stage functions are re-exported for custom workflows:
    detect_board, correct_perspective, extract_grid
"""

from __future__ import annotations

import cv2
import numpy as np

from .clustering import cluster_tiles as _cluster_tiles
from .color import compute_tile_descriptor
from .config import Config
from .detection import detect_board
from .distance import build_distance_matrix
from .grid import extract_grid
from .models import Result, TileDescriptor, TileGroup
from .perspective import correct_perspective
from .sampling import get_center_crop, get_patches


def analyze(image_path: str, config: Config | None = None) -> Result:
    """
    Run the full pipeline on a single image.

    Parameters
    ----------
    image_path:
        Path to the camera image containing the sample board.
    config:
        Optional configuration overrides. Defaults are used if omitted.

    Returns
    -------
    Result
        Typed result with tile groups and per-tile descriptors.
    """
    if config is None:
        config = Config()

    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not read image: {image_path!r}")

    marker_corners = detect_board(image, config)
    warped = correct_perspective(image, marker_corners, config)
    return extract_grid_and_cluster(warped, config)


def detect_board_and_warp(
    image_path: str, config: Config | None = None
) -> np.ndarray:
    """
    Stages 2-3: detect ArUco markers and apply perspective warp.

    Returns the warped board as a NumPy array (BGR). Useful for callers that
    want to cache the warped image and run the rest of the pipeline separately.
    """
    if config is None:
        config = Config()

    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not read image: {image_path!r}")

    marker_corners = detect_board(image, config)
    return correct_perspective(image, marker_corners, config)


def extract_grid_and_cluster(
    warped: np.ndarray, config: Config | None = None
) -> Result:
    """
    Stages 4-11: grid extraction, colour descriptors, and clustering.

    Accepts a pre-warped board image (e.g. from detect_board_and_warp).
    """
    if config is None:
        config = Config()

    grid_slots = extract_grid(warped, config)

    descriptors: dict[int, TileDescriptor] = {}
    for tile_idx, x, y, w, h in grid_slots:
        tile_img = warped[y : y + h, x : x + w]
        center = get_center_crop(tile_img, config)
        patches = get_patches(center)
        descriptors[tile_idx] = compute_tile_descriptor(patches, config)

    distance_matrix, tile_indices = build_distance_matrix(descriptors, config)
    groups = _cluster_tiles(distance_matrix, tile_indices, descriptors, config)

    return Result(groups=groups, descriptors=descriptors)


def cluster_tiles(
    descriptors: dict[int, TileDescriptor], config: Config | None = None
) -> Result:
    """
    Stages 9-11: build distance matrix and cluster from pre-computed descriptors.

    Useful when descriptors are already available (e.g. stored from a previous run).
    """
    if config is None:
        config = Config()

    distance_matrix, tile_indices = build_distance_matrix(descriptors, config)
    groups = _cluster_tiles(distance_matrix, tile_indices, descriptors, config)

    return Result(groups=groups, descriptors=descriptors)


__all__ = [
    "Config",
    "Result",
    "TileGroup",
    "TileDescriptor",
    "analyze",
    "detect_board_and_warp",
    "extract_grid_and_cluster",
    "cluster_tiles",
    "detect_board",
    "correct_perspective",
    "extract_grid",
]
