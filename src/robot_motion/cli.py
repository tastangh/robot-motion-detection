"""CLI for evaluating robot motion detection across one or all 4 test videos."""

from __future__ import annotations

import argparse
from pathlib import Path

from robot_motion.detector import RobotMotionDetector
from robot_motion.evaluator import MotionEvaluator


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="robot-motion",
        description="Perspective-rectified 3x3 grid Harris-corner robot motion detector.",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--video-id", type=int, choices=[1, 2, 3, 4], default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    ids = [args.video_id] if args.video_id is not None else [1, 2, 3, 4]
    det = RobotMotionDetector()
    total_correct = 0
    total_cells = 0
    for vid in ids:
        video = args.data_dir / f"tusas-odev2-test{vid}.mp4"
        ref = MotionEvaluator.load_matrix(args.data_dir / f"tusas-odev2-referans{vid}.txt")
        pred = det.analyze_video(video)
        ev = MotionEvaluator.compare(ref, pred)
        total_correct += ev.correct
        total_cells += ev.total
        print(
            f"[test{vid}] acc={ev.accuracy*100:5.2f}% ({ev.correct}/{ev.total}) "
            f"prec={ev.precision:.3f} rec={ev.recall:.3f} f1={ev.f1_score:.3f}"
        )
    if len(ids) > 1:
        print(f"[ALL  ] macro_acc={total_correct/max(total_cells,1)*100:5.2f}% ({total_correct}/{total_cells})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
