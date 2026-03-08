"""
Live ArUco marker viewer.

Shows a webcam feed (or a still image) with detected marker IDs,
corners, and board-position assignments overlaid.

Usage
-----
    uv run python aruco_viewer.py              # webcam feed
    uv run python aruco_viewer.py image.jpg    # still image
    uv run python aruco_viewer.py --dict DICT_6X6_50  # different dictionary
    uv run python aruco_viewer.py --show-marker 3      # display marker ID 3
    uv run python aruco_viewer.py --show-marker 0 1 2 3  # display all four board markers
"""

from __future__ import annotations

import argparse
import sys

import cv2
import numpy as np


_POSITION_LABELS = {0: "TL", 1: "TR", 2: "BL", 3: "BR"}
_POSITION_COLORS = {
    0: (0, 255, 0),    # TL – green
    1: (0, 200, 255),  # TR – yellow
    2: (255, 100, 0),  # BL – blue
    3: (0, 0, 255),    # BR – red
}
_DEFAULT_COLOR = (200, 200, 200)
_FAIL_COLOR = (0, 0, 255)  # red – marker failed minimum size check
_VALID_IDS = {1, 2, 3, 4}


def _marker_area(corners: np.ndarray) -> float:
    return float(cv2.contourArea(corners.reshape(-1, 1, 2).astype(np.float32)))


def _assign_positions(detected: list[tuple[int, np.ndarray]]) -> dict[int, int]:
    """Return {marker_index: position (0-3)} by spatial location."""
    if len(detected) < 4:
        return {}
    centroids = np.array([corners.mean(axis=0) for _, corners in detected])
    cx, cy = centroids.mean(axis=0)
    result: dict[int, int] = {}
    for i, (_, corners) in enumerate(detected):
        x, y = corners.mean(axis=0)
        if x <= cx and y <= cy:
            pos = 0
        elif x > cx and y <= cy:
            pos = 1
        elif x <= cx and y > cy:
            pos = 2
        else:
            pos = 3
        result[i] = pos
    return result


def annotate_frame(
    frame: np.ndarray,
    detector: cv2.aruco.ArucoDetector,
    min_area: int = 500,
) -> np.ndarray:
    corners, ids, _ = detector.detectMarkers(frame)
    out = frame.copy()

    if ids is None:
        cv2.putText(
            out, "No markers detected", (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, _FAIL_COLOR, 2, cv2.LINE_AA,
        )
        return out

    detected = [(int(ids[i][0]), corners[i][0]) for i in range(len(ids))]
    # Only spatially-assign markers that pass both the ID and size checks
    valid_detected = [
        (mid, pts) for mid, pts in detected
        if mid in _VALID_IDS and _marker_area(pts) >= min_area
    ]
    positions = _assign_positions(valid_detected)

    for i, (marker_id, pts) in enumerate(detected):
        pts_int = pts.astype(np.int32)
        area = _marker_area(pts)
        wrong_id = marker_id not in _VALID_IDS
        too_small = area < min_area

        if wrong_id or too_small:
            color = _FAIL_COLOR
        else:
            # Find index in valid_detected to look up position
            valid_idx = next(
                (j for j, (mid, _) in enumerate(valid_detected) if mid == marker_id),
                None,
            )
            pos = positions.get(valid_idx) if valid_idx is not None else None
            color = _POSITION_COLORS.get(pos, _DEFAULT_COLOR) if pos is not None else _DEFAULT_COLOR

        # Draw marker outline
        cv2.polylines(out, [pts_int.reshape(-1, 1, 2)], True, color, 2, cv2.LINE_AA)

        # Corner dots
        for pt in pts_int:
            cv2.circle(out, tuple(pt), 4, color, -1)

        # Label: ID + board position + failure reason
        cx, cy = pts_int.mean(axis=0).astype(int)
        if wrong_id:
            suffix = " (bad ID)"
        elif too_small:
            suffix = f" (too small: {int(area)}px²)"
        else:
            valid_idx = next(
                (j for j, (mid, _) in enumerate(valid_detected) if mid == marker_id),
                None,
            )
            pos = positions.get(valid_idx) if valid_idx is not None else None
            suffix = f" ({_POSITION_LABELS[pos]})" if pos is not None else ""

        label = f"ID {marker_id}{suffix}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        cv2.rectangle(out, (cx - 4, cy - th - 6), (cx + tw + 4, cy + 4), (0, 0, 0), -1)
        cv2.putText(
            out, label, (cx, cy),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA,
        )

    count = len(detected)
    valid_count = len(valid_detected)
    status = f"{valid_count}/{count} markers valid (IDs 1-4, ≥{min_area}px²)"
    cv2.putText(
        out, status, (10, out.shape[0] - 10),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA,
    )

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Live ArUco marker overlay viewer")
    parser.add_argument(
        "source", nargs="?", default=None,
        help="Image file path, or omit for webcam (camera index 0)",
    )
    parser.add_argument(
        "--dict", default="DICT_4X4_50", metavar="DICT",
        help="ArUco dictionary name (default: DICT_4X4_50)",
    )
    parser.add_argument(
        "--camera", type=int, default=0, metavar="N",
        help="Camera index when using webcam (default: 0)",
    )
    parser.add_argument(
        "--show-marker", action="store_true",
        help="Capture a single frame and show detection results (valid markers green, invalid red)",
    )
    parser.add_argument(
        "--min-area", type=int, default=500, metavar="PX2",
        help="Minimum marker area in pixels² to be considered valid (default: 500)",
    )
    args = parser.parse_args()

    dict_id = getattr(cv2.aruco, args.dict, None)
    if dict_id is None:
        print(f"Unknown ArUco dictionary: {args.dict}", file=sys.stderr)
        sys.exit(1)

    aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
    detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())

    window = "ArUco Viewer — press Q or ESC to quit"

    if args.show_marker:
        if args.source is not None:
            frame = cv2.imread(args.source)
            if frame is None:
                print(f"Could not read image: {args.source!r}", file=sys.stderr)
                sys.exit(1)
        else:
            cap = cv2.VideoCapture(args.camera)
            if not cap.isOpened():
                print(f"Could not open camera {args.camera}", file=sys.stderr)
                sys.exit(1)
            ret, frame = cap.read()
            cap.release()
            if not ret:
                print("Camera read failed", file=sys.stderr)
                sys.exit(1)
        out = annotate_frame(frame, detector, min_area=args.min_area)
        cv2.imshow(window, out)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    if args.source is not None:
        frame = cv2.imread(args.source)
        if frame is None:
            print(f"Could not read image: {args.source!r}", file=sys.stderr)
            sys.exit(1)
        out = annotate_frame(frame, detector, min_area=args.min_area)
        cv2.imshow(window, out)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Could not open camera {args.camera}", file=sys.stderr)
        sys.exit(1)

    print(f"Streaming from camera {args.camera} — press Q or ESC to quit")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Camera read failed", file=sys.stderr)
            break
        out = annotate_frame(frame, detector, min_area=args.min_area)
        cv2.imshow(window, out)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
