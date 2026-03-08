import numpy as np

from shadeboard.config import Config
from shadeboard.grid import extract_grid


def _blank_board(h=800, w=800):
    return np.zeros((h, w, 3), dtype=np.uint8)


def test_grid_count():
    board = _blank_board()
    slots = extract_grid(board)
    assert len(slots) == 16  # 4x4 default


def test_grid_indices_are_1_based():
    board = _blank_board()
    slots = extract_grid(board)
    indices = [s[0] for s in slots]
    assert indices == list(range(1, 17))


def test_grid_covers_full_board():
    board = _blank_board(800, 800)
    slots = extract_grid(board)
    total_area = sum(w * h for _, x, y, w, h in slots)
    assert total_area == 800 * 800


def test_grid_custom_size():
    board = _blank_board()
    cfg = Config(grid_rows=2, grid_cols=3)
    slots = extract_grid(board, cfg)
    assert len(slots) == 6
    assert slots[0][0] == 1
    assert slots[-1][0] == 6


def test_tile_dimensions():
    board = _blank_board(800, 800)
    slots = extract_grid(board)
    for _, x, y, w, h in slots:
        assert w == 200  # 800 / 4
        assert h == 200
