"""Harris-corner delta motion detector across a 3x3 rectified robot grid."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from robot_motion.config import MotionDetectorConfig
from robot_motion.rectifier import GridHomographyRectifier


class RobotMotionDetector:
    """Processes a video into a (seconds x 9) binary motion matrix ordered by Robot-1..Robot-9."""

    def __init__(self, config: MotionDetectorConfig | None = None) -> None:
        self.config = config or MotionDetectorConfig()

    def split_grid(self) -> list[tuple[int, int, int, int]]:
        w, h = self.config.target_size
        ch, cw = h // self.config.grid_rows, w // self.config.grid_cols
        return [
            (r * ch, (r + 1) * ch, c * cw, (c + 1) * cw)
            for r in range(self.config.grid_rows)
            for c in range(self.config.grid_cols)
        ]

    def harris_corner_count(self, gray_roi: np.ndarray) -> int:
        if gray_roi.size == 0:
            return 0
        dst = cv2.cornerHarris(
            np.float32(gray_roi),
            self.config.harris_block_size,
            self.config.harris_ksize,
            self.config.harris_k,
        )
        max_val = float(dst.max())
        if max_val <= 1e-6:
            return 0
        return int(np.sum(dst > self.config.harris_threshold_ratio * max_val))

    def detect_drop_start(self, video_path: Path, max_frames: int = 200) -> int:
        cap = cv2.VideoCapture(str(video_path))
        prev_gray = None
        for frame_idx in range(1, max_frames + 1):
            ret, frame = cap.read()
            if not ret:
                break
            gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (21, 21), 0)
            if prev_gray is not None:
                if float(np.sum(cv2.absdiff(prev_gray, gray))) > self.config.drop_diff_threshold:
                    cap.release()
                    return frame_idx + 5
            prev_gray = gray
        cap.release()
        return 0

    def analyze_video(
        self,
        video_path: Path,
        output_txt: Path | None = None,
        snapshot_path: Path | None = None,
    ) -> np.ndarray:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0 or fps > 120:
            fps = 30.0
        one_sec = int(round(fps))
        total_frames = int(fps * self.config.seconds)

        start_frame = self.detect_drop_start(video_path) + one_sec
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        rectifier = GridHomographyRectifier(self.config.target_size)
        grid = self.split_grid()
        motion_internal = np.zeros((self.config.seconds, 9), dtype=np.int64)
        buffers: list[list[int]] = [[] for _ in range(9)]
        prev_scores: list[int | None] = [None] * 9

        ret, first = cap.read()
        if ret:
            rect_first = rectifier.rectify(first)
            if rect_first is not None:
                g0 = cv2.cvtColor(rect_first, cv2.COLOR_BGR2GRAY)
                prev_scores = [self.harris_corner_count(g0[y1:y2, x1:x2]) for (y1, y2, x1, x2) in grid]

        sec_idx = 0
        frame_in_sec = 0
        processed = 0
        saved_snapshot = False

        while processed < total_frames and sec_idx < self.config.seconds:
            ret, frame = cap.read()
            if not ret:
                break
            rect = rectifier.rectify(frame)
            if rect is not None:
                g = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
                cur_scores = [0] * 9
                cur_motion = [0] * 9
                for i, (y1, y2, x1, x2) in enumerate(grid):
                    sc = self.harris_corner_count(g[y1:y2, x1:x2])
                    cur_scores[i] = sc
                    if prev_scores[i] is not None and abs(sc - prev_scores[i]) > self.config.harris_diff_threshold:
                        cur_motion[i] = 1
                    buffers[i].append(cur_motion[i])
                prev_scores = cur_scores

                if snapshot_path is not None and not saved_snapshot and sec_idx >= 5 and sum(cur_motion) >= 2:
                    canvas = rect.copy()
                    for i, (y1, y2, x1, x2) in enumerate(grid):
                        color = (0, 220, 0) if cur_motion[i] else (0, 0, 220)
                        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2 if cur_motion[i] else 1)
                        rid = self.config.cell_to_robot_id[i]
                        cv2.putText(canvas, f"R{rid}", (x1 + 6, y1 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(snapshot_path), canvas)
                    saved_snapshot = True

            processed += 1
            frame_in_sec += 1
            if frame_in_sec >= one_sec:
                for i in range(9):
                    if buffers[i] and (sum(buffers[i]) / len(buffers[i])) >= self.config.motion_second_ratio:
                        motion_internal[sec_idx, i] = 1
                buffers = [[] for _ in range(9)]
                sec_idx += 1
                frame_in_sec = 0

        cap.release()

        ordered_matrix = np.zeros((self.config.seconds, 9), dtype=np.int64)
        for internal_idx, robot_id in enumerate(self.config.cell_to_robot_id):
            ordered_matrix[:, robot_id - 1] = motion_internal[:, internal_idx]

        if output_txt is not None:
            output_txt.parent.mkdir(parents=True, exist_ok=True)
            lines = ["Saniye\t" + "\t".join(f"Robot-{i + 1}" for i in range(9))]
            for s in range(self.config.seconds):
                lines.append(f"{s + 1:<6}\t" + "\t".join(map(str, ordered_matrix[s])))
            output_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

        return ordered_matrix
