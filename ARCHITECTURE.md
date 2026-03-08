# shadeboard — Architecture

This document describes the full technical design of the shade-ml pipeline: how each stage works, why it was designed that way, and what the key parameters are.

---

## Table of Contents

1. [Pipeline Overview](#1-pipeline-overview)
2. [Board Detection (ArUco)](#2-board-detection-aruco)
3. [Perspective Correction](#3-perspective-correction)
4. [Grid Division](#4-grid-division)
5. [Safe Center Region](#5-safe-center-region)
6. [Multi-Patch Sampling](#6-multi-patch-sampling)
7. [Lab Color Conversion](#7-lab-color-conversion)
8. [Tile Color Descriptor](#8-tile-color-descriptor)
9. [Color Distance (Delta E)](#9-color-distance-delta-e)
10. [Tile Similarity Score](#10-tile-similarity-score)
11. [Tile Clustering](#11-tile-clustering)
12. [Output Format](#12-output-format)
13. [Public API Design](#13-public-api-design)
14. [Robustness Design](#14-robustness-design)
15. [Configuration Reference](#15-configuration-reference)

---

## 1. Pipeline Overview

```
Camera Image
    |
    v
[Board Detection]        -- Find the four ArUco corner markers
    |
    v
[Perspective Correction] -- Homography transform to normalize board orientation
    |
    v
[Grid Extraction]        -- Divide board into 4x4 tile slots
    |
    v
[Center Crop]            -- Take 60% center of each slot
    |
    v
[Patch Split]            -- Divide center into 4 sub-patches (2x2)
    |
    v
[Lab Conversion]         -- Convert each patch from RGB to CIELAB
    |
    v
[Color Descriptor]       -- Compute median Lab per patch, build tile descriptor
    |
    v
[Distance Matrix]        -- Compute pairwise Delta E between all tile descriptors
    |
    v
[Clustering]             -- Group tiles by color similarity
    |
    v
Output: Tile groups
```

---

## 2. Board Detection (ArUco)

**File:** `shadeboard/detection.py`

Four ArUco markers are attached to the physical corners of the sample board. The system uses OpenCV's ArUco detection module to locate them in the camera image.

Each marker has a unique ID (0–3), assigned to a fixed corner:

```
ID=0  ─────────────────  ID=1
  |                         |
  |    [tile grid area]     |
  |                         |
ID=2  ─────────────────  ID=3
```

The detector returns the four corner pixel coordinates of each marker. The inner corners (closest to the tile area) are used as the anchor points for the next stage.

**Why ArUco?**
ArUco markers are fast to detect, robust to partial occlusion, and uniquely identifiable by ID — which allows the system to reliably assign corners even if the board is rotated or the camera angle changes.

**Key parameters:**
- `ARUCO_DICT` — marker dictionary type (e.g., `DICT_4X4_50`)
- `MIN_MARKER_PERIMETER` — minimum detected marker size in pixels (rejects noise)

---

## 3. Perspective Correction

**File:** `shadeboard/perspective.py`

The four detected marker positions define a quadrilateral in the image. A homography matrix is computed that maps this quadrilateral to a fixed rectangular output canvas.

```
Input (camera view):          Output (normalized board):

  *─────────╮                 ┌──────────────────┐
   ╲         ╲                │                  │
    ╲  board  ╲      →        │  board (flat)    │
     ╲         ╲              │                  │
      ╰─────────*             └──────────────────┘
```

This step removes perspective distortion regardless of where the camera is mounted or tilted.

**Implementation:**
```
src_points = [top-left, top-right, bottom-left, bottom-right]  # from ArUco
dst_points = [0,0], [W,0], [0,H], [W,H]                       # output canvas
H = cv2.findHomography(src_points, dst_points)
warped = cv2.warpPerspective(image, H, (W, H))
```

**Key parameters:**
- `BOARD_OUTPUT_WIDTH`, `BOARD_OUTPUT_HEIGHT` — output canvas size in pixels
- `HOMOGRAPHY_METHOD` — `cv2.RANSAC` (default) for robustness against marker detection noise

---

## 4. Grid Division

**File:** `shadeboard/grid.py`

The normalized board is divided into a 4x4 grid of 16 equal tile slots.

```
┌─────┬─────┬─────┬─────┐
│  1  │  2  │  3  │  4  │
├─────┼─────┼─────┼─────┤
│  5  │  6  │  7  │  8  │
├─────┼─────┼─────┼─────┤
│  9  │ 10  │ 11  │ 12  │
├─────┼─────┼─────┼─────┤
│ 13  │ 14  │ 15  │ 16  │
└─────┴─────┴─────┴─────┘
```

Tile slot boundaries are computed by dividing the board canvas dimensions by 4. Each slot is referenced by `(row, col)` and assigned a tile index 1–16.

**Key parameters:**
- `GRID_ROWS`, `GRID_COLS` — default `4, 4`

---

## 5. Safe Center Region

**File:** `shadeboard/sampling.py`

Cloth tiles are physically placed in each slot. The edges of a slot are prone to:
- Shadows from the slot frame
- Partial overlap from misaligned tiles
- Specular highlights from fabric folds near edges

To avoid these artifacts, only the center 60% of each tile slot is used for analysis.

```
Full slot:
┌───────────────────┐
│   ╔═══════════╗   │
│   ║  SAMPLED  ║   │
│   ║  REGION   ║   │
│   ╚═══════════╝   │
└───────────────────┘
    ^  60% width  ^
```

The center crop is computed symmetrically by shrinking the slot bounding box by 20% on each side.

**Key parameters:**
- `CENTER_RATIO` — fraction of tile to keep (default: `0.6`)

---

## 6. Multi-Patch Sampling

**File:** `shadeboard/sampling.py`

Fabric is not uniform. A single cloth tile may have:
- Subtle weave patterns
- Small stains or worn areas
- Natural color variation in the material

Taking a single average of the whole center region would wash out real variation and could be misled by a single artifact. Instead, the center region is divided into four quadrant patches (2x2 grid):

```
┌────────┬────────┐
│   P1   │   P2   │
├────────┼────────┤
│   P3   │   P4   │
└────────┴────────┘
```

Each patch is analyzed independently. This allows:
- Detection of gradients or two-tone tiles
- Outlier patch detection (e.g., P2 has a stain — weight it down or exclude it)
- A richer descriptor than a single mean value

---

## 7. Lab Color Conversion

**File:** `shadeboard/color.py`

Each patch's pixels are converted from sRGB to CIELAB (L\*a\*b\*).

| Channel | Meaning |
|---|---|
| L\* | Lightness (0 = black, 100 = white) |
| a\* | Green (negative) to Red (positive) |
| b\* | Blue (negative) to Yellow (positive) |

**Why Lab?**
RGB is a device-dependent encoding. Equal numerical differences in RGB do not correspond to equal perceived color differences. CIELAB is designed so that Euclidean distance between two Lab values approximates human perception of color difference — which is exactly what this system needs.

Conversion path: `sRGB → linear RGB → XYZ (D65) → Lab`

In practice this is handled by `skimage.color.rgb2lab()`.

**Key parameters:**
- `LAB_ILLUMINANT` — reference white point (default: `D65`)

---

## 8. Tile Color Descriptor

**File:** `shadeboard/color.py`

For each patch, the median Lab value across all pixels is computed. The median is preferred over the mean because it is robust to outlier pixels (small stains, specular reflections).

```
Patch P1 pixels → median → (L1, a1, b1)
Patch P2 pixels → median → (L2, a2, b2)
Patch P3 pixels → median → (L3, a3, b3)
Patch P4 pixels → median → (L4, a4, b4)

overall_color = mean(P1, P2, P3, P4)
```

The tile descriptor is the 5-tuple:

```
tile_descriptor = (overall_color, P1, P2, P3, P4)
```

where each value is a 3-component Lab vector.

---

## 9. Color Distance (Delta E)

**File:** `shadeboard/distance.py`

The perceptual distance between two tile descriptors is computed using Delta E.

**Basic Delta E (CIE76):**
```
ΔE = sqrt((ΔL*)² + (Δa*)² + (Δb*)²)
```

This is the Euclidean distance in Lab space. Acceptable for colors that are not too saturated and where speed matters.

**CIEDE2000 (recommended):**
A refined formula that corrects for known perceptual non-uniformities in Lab space — particularly for saturated blues, near-neutral colors, and lightness. This is the industry standard for color matching in textile and paint industries.

The system defaults to CIEDE2000 via the `colormath` library.

**Thresholds (approximate):**

| ΔE value | Perceived difference |
|---|---|
| < 1.0 | Not perceptible |
| 1–2 | Perceptible on close inspection |
| 2–10 | Perceptible but similar |
| > 10 | Different colors |

---

## 10. Tile Similarity Score

**File:** `shadeboard/distance.py`

When comparing two tiles, a single overall distance does not capture patch-level differences. The system computes a weighted composite distance:

```
D(tile_i, tile_j) =
    0.40 × ΔE(overall_i, overall_j)
  + 0.15 × ΔE(P1_i, P1_j)
  + 0.15 × ΔE(P2_i, P2_j)
  + 0.15 × ΔE(P3_i, P3_j)
  + 0.15 × ΔE(P4_i, P4_j)
```

The overall color carries the most weight. The patch-level distances contribute detail — they can distinguish tiles that look the same on average but differ locally (e.g., gradient vs. flat).

**Key parameters:**
- `WEIGHT_OVERALL` — default `0.40`
- `WEIGHT_PATCH` — default `0.15` per patch

---

## 11. Tile Clustering

**File:** `shadeboard/clustering.py`

With a 16x16 pairwise distance matrix in hand, tiles are grouped into clusters using unsupervised clustering.

**Recommended: DBSCAN**

DBSCAN (Density-Based Spatial Clustering of Applications with Noise) is a strong first choice because:
- It does not require specifying the number of groups (K) in advance
- It handles arbitrary cluster shapes in the distance space
- It natively labels outlier tiles as noise (useful for tiles that do not match any group)

```
from sklearn.cluster import DBSCAN

labels = DBSCAN(eps=5.0, min_samples=1, metric='precomputed').fit_predict(distance_matrix)
```

**Alternatives:**

| Method | When to use |
|---|---|
| DBSCAN | Default — unknown number of groups, outlier detection needed |
| Agglomerative | When a dendrogram or hierarchy of merges is useful |
| K-Means | When the number of color groups is fixed and known in advance |
| Threshold | Simplest option — link tiles with ΔE below a fixed cutoff |

**Key parameters:**
- `DBSCAN_EPS` — maximum distance to consider two tiles in the same cluster (default: `5.0` in Delta E units)
- `DBSCAN_MIN_SAMPLES` — minimum tiles to form a cluster (default: `1` — every tile belongs to some group)

---

## 12. Output Format

**File:** `shadeboard/visualization.py`, `shadeboard/__main__.py`

**JSON:**
```json
{
  "groups": [
    { "group_id": 0, "tiles": [1, 5, 13], "representative_color": [62.1, 8.4, -12.3] },
    { "group_id": 1, "tiles": [2, 6, 10], "representative_color": [44.7, -5.2, 18.1] },
    { "group_id": -1, "tiles": [8], "note": "outlier" }
  ]
}
```

Group ID `-1` is reserved for outliers (tiles that do not fit any cluster), following the DBSCAN convention.

**Annotated image:**
The pipeline can optionally render the warped board with each tile colored by its cluster label and labeled with its group ID.

---

## 13. Public API Design

**Files:** `shadeboard/__init__.py`, `shadeboard/models.py`, `shadeboard/config.py`

shade-ml is designed to function as both a standalone CLI tool and an importable Python library. The internal pipeline modules (`detection`, `perspective`, `grid`, `sampling`, `color`, `distance`, `clustering`) are kept as pure functions with no side effects, making them composable from any calling context.

### Entry points

`__init__.py` re-exports a stable public surface:

```
shadeboard.analyze()         # Full pipeline — image path in, Result out
shadeboard.detect_board()    # Stages 2–3: ArUco detection + perspective warp
shadeboard.extract_grid()    # Stages 4–8: grid extraction + color descriptors
shadeboard.cluster_tiles()   # Stages 9–11: distance matrix + clustering
```

Callers can use the full pipeline via `analyze()` or compose individual stages for custom workflows (e.g., reusing a cached warped image across multiple runs).

### Configuration

All parameters are encapsulated in a `Config` dataclass (`shadeboard/config.py`). Every public function accepts an optional `config` argument. If omitted, sensible defaults are used. This avoids global state and makes the library safe to use from concurrent or multi-tenant applications.

```python
@dataclass
class Config:
    aruco_dict: str = "DICT_4X4_50"
    board_output_width: int = 800
    board_output_height: int = 800
    grid_rows: int = 4
    grid_cols: int = 4
    center_ratio: float = 0.6
    lab_illuminant: str = "D65"
    weight_overall: float = 0.40
    weight_patch: float = 0.15
    distance_metric: str = "ciede2000"
    dbscan_eps: float = 5.0
    dbscan_min_samples: int = 1
```

### Result model

`analyze()` returns a `Result` dataclass (`shadeboard/models.py`), not a raw dict. This gives callers typed access to the output while still supporting serialization:

```python
@dataclass
class TileGroup:
    group_id: int           # -1 = outlier (DBSCAN convention)
    tiles: list[int]        # 1-based tile indices
    representative_color: tuple[float, float, float]  # Lab

@dataclass
class Result:
    groups: list[TileGroup]
    descriptors: dict[int, TileDescriptor]  # keyed by tile index

    def to_dict(self) -> dict: ...
    def to_json(self) -> str: ...
```

### CLI vs. library boundary

`__main__.py` is the only file that handles argument parsing, file I/O, and process exit codes. All business logic lives in the library modules. This means the library can be imported with no CLI-related side effects.

---

## 14. Robustness Design

| Problem | Mitigation |
|---|---|
| Camera angle variation | Homography correction from ArUco markers |
| Lighting variation | Lab color space (L\* separates lightness from chroma) |
| Tile misalignment | 60% center crop discards edge regions |
| Fabric wrinkles and texture | Median per patch (robust to outlier pixels) |
| Small stains | Patch-level analysis isolates affected patches; weighted scoring limits impact |
| Partial marker occlusion | RANSAC-based homography (tolerates noisy corner estimates) |
| Unknown number of color groups | DBSCAN requires no K parameter |

---

## 15. Configuration Reference

All parameters are defined in `shadeboard/config.py`.

| Parameter | Default | Description |
|---|---|---|
| `ARUCO_DICT` | `DICT_4X4_50` | ArUco marker dictionary |
| `BOARD_OUTPUT_WIDTH` | `800` | Warped board canvas width (px) |
| `BOARD_OUTPUT_HEIGHT` | `800` | Warped board canvas height (px) |
| `GRID_ROWS` | `4` | Number of tile rows |
| `GRID_COLS` | `4` | Number of tile columns |
| `CENTER_RATIO` | `0.6` | Fraction of tile slot used for sampling |
| `LAB_ILLUMINANT` | `D65` | White point for Lab conversion |
| `WEIGHT_OVERALL` | `0.40` | Weight of overall color in distance score |
| `WEIGHT_PATCH` | `0.15` | Weight per patch in distance score |
| `DISTANCE_METRIC` | `ciede2000` | Delta E formula (`cie76` or `ciede2000`) |
| `DBSCAN_EPS` | `5.0` | Max Delta E within a cluster |
| `DBSCAN_MIN_SAMPLES` | `1` | Min tiles to form a cluster |
