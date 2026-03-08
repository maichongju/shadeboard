import numpy as np
import pytest

from shadeboard.color import compute_tile_descriptor, patch_to_lab_median


def _uniform_patch(r, g, b, h=50, w=50):
    """BGR patch (OpenCV convention) filled with a single colour."""
    patch = np.zeros((h, w, 3), dtype=np.uint8)
    patch[:, :, 0] = b
    patch[:, :, 1] = g
    patch[:, :, 2] = r
    return patch


def test_patch_to_lab_median_returns_three_values():
    patch = _uniform_patch(128, 64, 200)
    lab = patch_to_lab_median(patch)
    assert len(lab) == 3


def test_patch_to_lab_median_white():
    white = _uniform_patch(255, 255, 255)
    L, a, b = patch_to_lab_median(white)
    assert L == pytest.approx(100.0, abs=1.0)
    assert a == pytest.approx(0.0, abs=1.0)
    assert b == pytest.approx(0.0, abs=1.0)


def test_patch_to_lab_median_black():
    black = _uniform_patch(0, 0, 0)
    L, a, b = patch_to_lab_median(black)
    assert L == pytest.approx(0.0, abs=1.0)


def test_uniform_patch_descriptor():
    """A tile of identical patches should have overall == any patch value."""
    patch = _uniform_patch(200, 100, 50)
    patches = [patch] * 4
    desc = compute_tile_descriptor(patches)
    assert desc.overall == pytest.approx(desc.p1, abs=0.01)
    assert desc.overall == pytest.approx(desc.p2, abs=0.01)


def test_descriptor_overall_is_mean_of_patches():
    patches = [
        _uniform_patch(255, 0, 0),
        _uniform_patch(0, 255, 0),
        _uniform_patch(0, 0, 255),
        _uniform_patch(128, 128, 128),
    ]
    desc = compute_tile_descriptor(patches)
    expected_L = np.mean([desc.p1[0], desc.p2[0], desc.p3[0], desc.p4[0]])
    assert desc.overall[0] == pytest.approx(expected_L, abs=0.01)
