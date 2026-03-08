import numpy as np
import pytest

from shadeboard.clustering import cluster_tiles
from shadeboard.config import Config
from shadeboard.models import TileDescriptor


def _desc(L):
    lab = (float(L), 0.0, 0.0)
    return TileDescriptor(overall=lab, p1=lab, p2=lab, p3=lab, p4=lab)


def _dist_matrix(values):
    """Build a simple L1 distance matrix from scalar values."""
    n = len(values)
    m = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            m[i, j] = abs(values[i] - values[j])
    return m


def test_all_same_color_one_group():
    descs = {i: _desc(50.0) for i in range(1, 5)}
    matrix = _dist_matrix([50.0] * 4)
    indices = list(range(1, 5))
    groups = cluster_tiles(matrix, indices, descs)
    # All identical → one cluster
    assert len(groups) == 1
    assert groups[0].group_id == 0


def test_two_distinct_clusters():
    # Tiles 1-2 near L=10, tiles 3-4 near L=90 — far apart
    values = [10.0, 11.0, 90.0, 91.0]
    descs = {i + 1: _desc(v) for i, v in enumerate(values)}
    matrix = _dist_matrix(values)
    indices = list(range(1, 5))
    cfg = Config(dbscan_eps=5.0)
    groups = cluster_tiles(matrix, indices, descs, cfg)
    assert len(groups) == 2


def test_outlier_gets_minus_one():
    # One tile is very far from all others → DBSCAN outlier with min_samples=2
    values = [50.0, 51.0, 52.0, 200.0]
    descs = {i + 1: _desc(v) for i, v in enumerate(values)}
    matrix = _dist_matrix(values)
    indices = list(range(1, 5))
    cfg = Config(dbscan_eps=5.0, dbscan_min_samples=2)
    groups = cluster_tiles(matrix, indices, descs, cfg)
    group_ids = [g.group_id for g in groups]
    assert -1 in group_ids


def test_representative_color_length():
    descs = {i: _desc(float(i * 5)) for i in range(1, 5)}
    matrix = _dist_matrix([float(i * 5) for i in range(1, 5)])
    indices = list(range(1, 5))
    groups = cluster_tiles(matrix, indices, descs)
    for g in groups:
        assert len(g.representative_color) == 3


def test_all_tiles_accounted_for():
    values = [10.0, 11.0, 90.0, 91.0]
    descs = {i + 1: _desc(v) for i, v in enumerate(values)}
    matrix = _dist_matrix(values)
    indices = list(range(1, 5))
    groups = cluster_tiles(matrix, indices, descs)
    all_tiles = sorted(t for g in groups for t in g.tiles)
    assert all_tiles == list(range(1, 5))
