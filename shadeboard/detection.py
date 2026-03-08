from __future__ import annotations

import cv2
import numpy as np

from .config import Config

# Keys are board position (0=TL, 1=TR, 2=BL, 3=BR).
# ArUco corners per marker are ordered [TL, TR, BR, BL].
# The inner corner is the one facing the board centre.
_INNER_CORNER_BY_POSITION = {
    0: 2,  # board TL marker -> its BR corner
    1: 3,  # board TR marker -> its BL corner
    2: 1,  # board BL marker -> its TR corner
    3: 0,  # board BR marker -> its TL corner
}


def _assign_positions(
    detected: list[np.ndarray],
) -> dict[int, np.ndarray]:
    """
    Assign board positions (0=TL, 1=TR, 2=BL, 3=BR) to detected markers
    purely from their spatial location in the image.

    Strategy: compute each marker's centroid, then classify by whether it is
    above/below and left/right of the overall centroid of all four markers.
    """
    centroids = np.array([m.mean(axis=0) for m in detected])  # (N, 2)
    cx, cy = centroids.mean(axis=0)

    positioned: dict[int, np.ndarray] = {}
    for marker, (x, y) in zip(detected, centroids):
        if x <= cx and y <= cy:
            pos = 0  # TL
        elif x > cx and y <= cy:
            pos = 1  # TR
        elif x <= cx and y > cy:
            pos = 2  # BL
        else:
            pos = 3  # BR
        if pos in positioned:
            raise ValueError(
                "Two markers occupy the same board quadrant. "
                "Ensure exactly one marker is placed at each corner."
            )
        positioned[pos] = marker

    return positioned


def _marker_area(corners: np.ndarray) -> float:
    """Return the area (px²) of a marker's corner quadrilateral via the shoelace formula."""
    return float(cv2.contourArea(corners.reshape(-1, 1, 2).astype(np.float32)))


def detect_board(
    image: np.ndarray, config: Config | None = None
) -> dict[int, np.ndarray]:
    """
    Detect the four ArUco corner markers on the sample board.

    Marker IDs are ignored — corners are assigned by spatial position:
        0 = top-left, 1 = top-right, 2 = bottom-left, 3 = bottom-right

    Returns a dict mapping position key (0-3) to the marker's corner array
    (shape 4x2). Pass the result to inner_corner() or correct_perspective().

    Raises ValueError if fewer than 4 valid markers are detected.
    """
    if config is None:
        config = Config()

    _VALID_IDS = {1, 2, 3, 4}

    aruco_dict_id = getattr(cv2.aruco, config.aruco_dict)
    aruco_dict = cv2.aruco.getPredefinedDictionary(aruco_dict_id)
    parameters = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)

    corners, ids, _ = detector.detectMarkers(image)

    if ids is None:
        raise ValueError(
            "Expected 4 ArUco markers (IDs 1–4), found none. "
            "Check lighting, marker size, and that all four markers are visible."
        )

    # Keep only markers with IDs 1–4
    id_filtered = [
        (corners[i][0], int(ids[i][0]))
        for i in range(len(ids))
        if int(ids[i][0]) in _VALID_IDS
    ]

    # Reject markers whose area is below the minimum threshold
    too_small = [
        (c, mid) for c, mid in id_filtered
        if _marker_area(c) < config.min_marker_area
    ]
    valid = [
        (c, mid) for c, mid in id_filtered
        if _marker_area(c) >= config.min_marker_area
    ]

    if too_small:
        small_ids = [mid for _, mid in too_small]
        areas = [round(_marker_area(c)) for c, _ in too_small]
        raise ValueError(
            f"Marker(s) {small_ids} are too small (areas: {areas} px²; "
            f"minimum required: {config.min_marker_area} px²). "
            "Move the camera closer or ensure markers are fully visible."
        )

    if len(valid) < 4:
        found_ids = [int(ids[i][0]) for i in range(len(ids))]
        raise ValueError(
            f"Expected markers with IDs 1–4, but found only {[mid for _, mid in valid]} "
            f"(all detected IDs: {found_ids}). "
            "Ensure markers 1, 2, 3, and 4 are all visible."
        )

    detected = [c for c, _ in valid]  # list of (4, 2) arrays
    return _assign_positions(detected)


def inner_corner(marker_corners: dict[int, np.ndarray], position: int) -> np.ndarray:
    """Return the single inner-corner point for the given board position (0-3)."""
    return marker_corners[position][_INNER_CORNER_BY_POSITION[position]]
