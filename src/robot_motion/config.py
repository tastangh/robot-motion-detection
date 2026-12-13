"""Configuration dataclass for 3x3 grid robot motion detection."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MotionDetectorConfig:
    """Parameters for homography rectification and Harris corner motion detection."""

    seconds: int = 60
    grid_rows: int = 3
    grid_cols: int = 3
    target_size: tuple[int, int] = (360, 360)
    drop_diff_threshold: float = 300_000.0
    harris_block_size: int = 2
    harris_ksize: int = 3
    harris_k: float = 0.06
    harris_threshold_ratio: float = 0.02
    harris_diff_threshold: int = 3
    motion_second_ratio: float = 0.20
    # Maps row-major 3x3 cell index (0..8) to 1-based Robot ID (1..9)
    cell_to_robot_id: tuple[int, ...] = (7, 1, 4, 8, 2, 5, 9, 3, 6)
