from dataclasses import dataclass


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
    min_marker_area: int = 500  # minimum marker area in pixels² to reject noise/false detections
