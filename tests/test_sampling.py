import numpy as np
import pytest

from shadeboard.config import Config
from shadeboard.sampling import get_center_crop, get_patches


def _tile(h=100, w=100):
    return np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)


def test_center_crop_smaller_than_tile():
    tile = _tile(100, 100)
    crop = get_center_crop(tile)
    assert crop.shape[0] < tile.shape[0]
    assert crop.shape[1] < tile.shape[1]


def test_center_crop_ratio():
    tile = _tile(100, 100)
    cfg = Config(center_ratio=0.6)
    crop = get_center_crop(tile, cfg)
    # 60% of 100 = 60 pixels (margins of 20 each side)
    assert crop.shape[0] == 60
    assert crop.shape[1] == 60


def test_center_crop_full_ratio():
    tile = _tile(100, 100)
    cfg = Config(center_ratio=1.0)
    crop = get_center_crop(tile, cfg)
    assert crop.shape == tile.shape


def test_get_patches_returns_four():
    crop = _tile(60, 60)
    patches = get_patches(crop)
    assert len(patches) == 4


def test_get_patches_cover_full_crop():
    crop = _tile(60, 60)
    patches = get_patches(crop)
    total = sum(p.shape[0] * p.shape[1] for p in patches)
    assert total == 60 * 60


def test_get_patches_no_overlap():
    # Each pixel of the crop should appear in exactly one patch
    crop = np.arange(60 * 60 * 3, dtype=np.uint8).reshape(60, 60, 3)
    p1, p2, p3, p4 = get_patches(crop)
    top = np.concatenate([p1, p2], axis=1)
    bottom = np.concatenate([p3, p4], axis=1)
    reconstructed = np.concatenate([top, bottom], axis=0)
    np.testing.assert_array_equal(reconstructed, crop)
