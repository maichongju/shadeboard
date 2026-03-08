"""
CLI entry point for shadeboard.

Usage
-----
    uv run shadeboard <image>
    uv run shadeboard <image> --output-json results.json
    uv run shadeboard <image> --output-image annotated.jpg
    uv run shadeboard <image> --preview             # show on screen
    uv run shadeboard <image> --preview preview.jpg  # save to file
    uv run shadeboard <image> --show-marker          # display board marker images
    uv run shadeboard <image> --eps 3.0 --metric cie76

All business logic lives in the library modules. This file only handles
argument parsing, file I/O, and process exit codes.
"""

from __future__ import annotations

import argparse
import json
import sys


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="shadeboard",
        description="Detect and group cloth tile colours from a sample board image.",
    )
    parser.add_argument("image", help="Path to input image")
    parser.add_argument(
        "--output-json", "-o", metavar="FILE", help="Write JSON output to FILE"
    )
    parser.add_argument(
        "--output-image", "-i", metavar="FILE", help="Write annotated board image to FILE"
    )
    parser.add_argument(
        "--eps",
        type=float,
        default=5.0,
        metavar="N",
        help="DBSCAN eps — max Delta E within a cluster (default: 5.0)",
    )
    parser.add_argument(
        "--metric",
        choices=["cie76", "ciede2000"],
        default="ciede2000",
        help="Delta E formula (default: ciede2000)",
    )
    parser.add_argument(
        "--center-ratio",
        type=float,
        default=0.6,
        metavar="F",
        help="Fraction of tile slot used for sampling (default: 0.6)",
    )
    parser.add_argument(
        "--grid-rows", type=int, default=4, help="Number of tile rows (default: 4)"
    )
    parser.add_argument(
        "--grid-cols", type=int, default=4, help="Number of tile columns (default: 4)"
    )
    parser.add_argument(
        "--show-marker",
        action="store_true",
        help="Detect ArUco markers in the image and display them with their IDs.",
    )
    parser.add_argument(
        "--preview",
        nargs="?",
        const=True,
        metavar="FILE",
        help=(
            "Grid-only preview without clustering. "
            "Omit FILE to show on screen; provide FILE to save to disk."
        ),
    )

    args = parser.parse_args()

    from . import Config, analyze, detect_board, detect_board_and_warp
    from .perspective import correct_perspective
    from .visualization import annotate_board, draw_grid, draw_grid_overlay

    if args.show_marker:
        import cv2

        image = cv2.imread(args.image)
        if image is None:
            print(f"Error: Could not read image: {args.image!r}", file=sys.stderr)
            sys.exit(1)

        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())
        corners, ids, _ = detector.detectMarkers(image)

        if ids is None:
            print("No ArUco markers detected.", file=sys.stderr)
            sys.exit(1)

        out = image.copy()
        for i, marker_id in enumerate(ids.flatten()):
            pts = corners[i][0].astype(int)
            cv2.polylines(out, [pts.reshape(-1, 1, 2)], True, (0, 255, 0), 3, cv2.LINE_AA)
            cx, cy = pts.mean(axis=0).astype(int)
            label = f"ID {marker_id}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            cv2.rectangle(out, (cx - 4, cy - th - 6), (cx + tw + 4, cy + 4), (0, 0, 0), -1)
            cv2.putText(out, label, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)

        cv2.imshow("shadeboard markers — press any key to close", out)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    config = Config(
        dbscan_eps=args.eps,
        distance_metric=args.metric,
        center_ratio=args.center_ratio,
        grid_rows=args.grid_rows,
        grid_cols=args.grid_cols,
    )

    if args.preview is not None:
        import cv2

        try:
            image = cv2.imread(args.image)
            if image is None:
                raise ValueError(f"Could not read image: {args.image!r}")
            marker_corners = detect_board(image, config)
            preview = draw_grid_overlay(image, marker_corners, config)
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)
        if isinstance(args.preview, str):
            cv2.imwrite(args.preview, preview)
            print(f"Grid preview written to {args.preview}", file=sys.stderr)
        else:
            cv2.imshow("shadeboard preview — press any key to close", preview)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return

    try:
        result = analyze(args.image, config)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    json_str = result.to_json()
    print(json_str)

    if args.output_json:
        with open(args.output_json, "w") as f:
            f.write(json_str)
        print(f"JSON written to {args.output_json}", file=sys.stderr)

    if args.output_image:
        import cv2

        import numpy as np

        image = cv2.imread(args.image)
        marker_corners = detect_board(image, config)
        warped = correct_perspective(image, marker_corners, config)
        annotated = annotate_board(warped, result, config)
        cv2.imwrite(args.output_image, annotated)
        print(f"Annotated image written to {args.output_image}", file=sys.stderr)


if __name__ == "__main__":
    main()
