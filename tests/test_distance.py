import numpy as np
import pytest

from shadeboard.config import Config
from shadeboard.distance import build_distance_matrix, tile_distance
from shadeboard.models import TileDescriptor


def _desc(L, a, b):
    lab = (L, a, b)
    return TileDescriptor(overall=lab, p1=lab, p2=lab, p3=lab, p4=lab)


def test_identical_tiles_distance_zero():
    d = _desc(50.0, 5.0, -5.0)
    assert tile_distance(d, d) == pytest.approx(0.0, abs=1e-6)


def test_distance_symmetric():
    d1 = _desc(50.0, 5.0, -5.0)
    d2 = _desc(60.0, 2.0, 10.0)
    assert tile_distance(d1, d2) == pytest.approx(tile_distance(d2, d1), abs=1e-6)


def test_distance_positive():
    d1 = _desc(50.0, 5.0, -5.0)
    d2 = _desc(80.0, -10.0, 20.0)
    assert tile_distance(d1, d2) > 0


def test_cie76_metric():
    cfg = Config(distance_metric="cie76")
    d1 = _desc(50.0, 0.0, 0.0)
    d2 = _desc(60.0, 0.0, 0.0)
    dist = tile_distance(d1, d2, cfg)
    # Pure lightness diff of 10 → weighted: 0.40*10 + 4*0.15*10 = 10
    assert dist == pytest.approx(10.0, abs=0.01)


def test_build_distance_matrix_shape():
    descs = {i: _desc(float(i * 5), 0.0, 0.0) for i in range(1, 5)}
    matrix, indices = build_distance_matrix(descs)
    assert matrix.shape == (4, 4)
    assert indices == [1, 2, 3, 4]


def test_build_distance_matrix_symmetric():
    descs = {i: _desc(float(i * 10), 0.0, 0.0) for i in range(1, 5)}
    matrix, _ = build_distance_matrix(descs)
    np.testing.assert_array_almost_equal(matrix, matrix.T)


def test_build_distance_matrix_zero_diagonal():
    descs = {i: _desc(float(i * 10), 0.0, 0.0) for i in range(1, 5)}
    matrix, _ = build_distance_matrix(descs)
    np.testing.assert_array_almost_equal(np.diag(matrix), np.zeros(4))
