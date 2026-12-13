"""Unit and integration tests for robot_motion."""

from pathlib import Path

import numpy as np

from robot_motion.detector import RobotMotionDetector
from robot_motion.evaluator import MotionEvaluator


def test_grid_split_and_harris_corner_response() -> None:
    det = RobotMotionDetector()
    cells = det.split_grid()
    assert len(cells) == 9
    # Checkerboard pattern yields strong Harris corners
    img = np.zeros((120, 120), dtype=np.uint8)
    img[::20, :] = 255
    img[:, ::20] = 255
    assert det.harris_corner_count(img) > 0


def test_reference_matrix_loading_and_comparison() -> None:
    ref = MotionEvaluator.load_matrix(Path("data/tusas-odev2-referans1.txt"))
    assert ref.shape == (60, 9)
    ev = MotionEvaluator.compare(ref, ref)
    assert ev.accuracy == 1.0


def test_video1_live_accuracy() -> None:
    det = RobotMotionDetector()
    ref = MotionEvaluator.load_matrix(Path("data/tusas-odev2-referans1.txt"))
    pred = det.analyze_video(Path("data/tusas-odev2-test1.mp4"))
    ev = MotionEvaluator.compare(ref, pred)
    assert pred.shape == (60, 9)
    assert ev.accuracy >= 0.70
