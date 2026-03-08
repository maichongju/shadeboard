# shadeboard

Automated cloth tile color detection and grouping using computer vision and perceptual color analysis.

Given a photo of a board holding fabric swatches, shadeboard detects each tile, extracts its color profile, and clusters tiles with visually similar colors — automatically and consistently, regardless of camera angle or ambient lighting.

---

## Overview

Manual color matching of fabric samples is slow, subjective, and inconsistent across operators. shadeboard replaces that process with a reproducible pipeline:

1. A camera captures a photo of the sample board
2. Four ArUco markers on the board corners anchor the coordinate system
3. A homography transform flattens the board to a normalized top-down view
4. The board is divided into a 4x4 grid of tile slots
5. Only the center 60% of each tile is sampled — avoiding edge shadows and placement errors
6. Each center region is split into four patches, each analyzed independently
7. Colors are converted from RGB to CIELAB for perceptually accurate comparison
8. A weighted color descriptor is built per tile
9. Tiles are clustered by color similarity using Delta E distance

---

## Requirements

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) for dependency management

---

## Setup

```bash
# Clone the repo
git clone https://github.com/visionx/shadeboard.git
cd shadeboard

# Create virtual environment and install dependencies
uv sync
```

---

## Usage

### CLI

```bash
# Run the full pipeline — prints JSON to stdout
uv run shadeboard board.jpg

# Save JSON output to a file
uv run shadeboard board.jpg --output-json results.json

# Save annotated board image (tiles coloured by cluster group)
uv run shadeboard board.jpg --output-image annotated.jpg

# Grid-only preview — verify marker detection before running analysis
uv run shadeboard board.jpg --preview              # show on screen
uv run shadeboard board.jpg --preview preview.jpg  # save to file

# Tune clustering and grid
uv run shadeboard board.jpg --eps 3.0 --metric cie76
uv run shadeboard board.jpg --grid-rows 4 --grid-cols 4 --center-ratio 0.6
```

### Python API

shadeboard is also importable as a regular Python package, so it can be embedded in larger pipelines, web services, or automation scripts.

```python
from shadeboard import analyze

result = analyze("board.jpg")

for group in result.groups:
    print(f"Group {group.group_id}: tiles {group.tiles}")
```

**Step-by-step access** — run individual pipeline stages for custom workflows:

```python
from shadeboard import detect_board_and_warp, extract_grid_and_cluster, cluster_tiles

warped = detect_board_and_warp("board.jpg")       # ArUco detection + perspective warp
result = extract_grid_and_cluster(warped)          # grid extraction + color descriptors + clustering
```

**Custom configuration** — override any parameter without touching defaults:

```python
from shadeboard import analyze
from shadeboard.config import Config

cfg = Config(grid_rows=6, grid_cols=6, dbscan_eps=3.0)
result = analyze("board.jpg", config=cfg)
```

**Result object** — the return value is a plain dataclass, JSON-serializable:

```python
result.groups          # list of TileGroup(group_id, tiles, representative_color)
result.descriptors     # per-tile Lab descriptors, keyed by tile index
result.to_dict()       # serialize to plain dict
result.to_json()       # serialize to JSON string
```

---

## Project Structure

```
shadeboard/
├── shadeboard/
│   ├── __init__.py          # Public API: analyze(), detect_board(), extract_grid(), cluster_tiles()
│   ├── __main__.py          # CLI entry point
│   ├── config.py            # Config dataclass with all tunable parameters
│   ├── models.py            # Result, TileGroup, TileDescriptor dataclasses
│   ├── detection.py         # ArUco marker detection and board localization
│   ├── perspective.py       # Homography and board normalization
│   ├── grid.py              # Tile grid extraction
│   ├── sampling.py          # Center region and patch extraction
│   ├── color.py             # RGB-to-Lab conversion and color descriptors
│   ├── distance.py          # Delta E / CIEDE2000 tile distance
│   ├── clustering.py        # Tile grouping (DBSCAN / agglomerative)
│   └── visualization.py     # Output rendering
├── tests/
├── pyproject.toml
├── README.md
└── ARCHITECTURE.md
```

---

## Output

The system outputs a grouping of tile positions. Tiles in the same group share a visually similar color. The output can be consumed as JSON, rendered as an annotated image, or forwarded to downstream systems.

Example JSON output:

```json
{
  "groups": [
    { "group_id": 0, "tiles": [1, 5, 9] },
    { "group_id": 1, "tiles": [2, 6] },
    { "group_id": 2, "tiles": [3, 4, 7, 8, 10] }
  ]
}
```

---

## Technical Details

See [ARCHITECTURE.md](ARCHITECTURE.md) for a full breakdown of the pipeline, algorithm choices, configuration parameters, and design rationale.

---

## Dependencies

| Library         | Purpose                                  |
| --------------- | ---------------------------------------- |
| `opencv-python` | ArUco marker detection, image transforms |
| `numpy`         | Array operations                         |
| `scikit-image`  | RGB to Lab color conversion              |
| `scikit-learn`  | DBSCAN clustering                        |
| `colormath`     | CIEDE2000 Delta E computation            |

---

## License

MIT
