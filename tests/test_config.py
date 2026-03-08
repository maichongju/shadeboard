from shadeboard.config import Config


def test_defaults():
    cfg = Config()
    assert cfg.aruco_dict == "DICT_4X4_50"
    assert cfg.board_output_width == 800
    assert cfg.board_output_height == 800
    assert cfg.grid_rows == 4
    assert cfg.grid_cols == 4
    assert cfg.center_ratio == 0.6
    assert cfg.weight_overall == 0.40
    assert cfg.weight_patch == 0.15
    assert cfg.distance_metric == "ciede2000"
    assert cfg.dbscan_eps == 5.0
    assert cfg.dbscan_min_samples == 1


def test_override():
    cfg = Config(grid_rows=6, grid_cols=6, dbscan_eps=3.0)
    assert cfg.grid_rows == 6
    assert cfg.grid_cols == 6
    assert cfg.dbscan_eps == 3.0
    assert cfg.board_output_width == 800  # unchanged default
