"""Perspective homography estimation and 3x3 arena rectification."""

from __future__ import annotations

import cv2
import numpy as np


class GridHomographyRectifier:
    """Finds the largest near-square quadrilateral arena and rectifies it to target_size."""

    def __init__(self, target_size: tuple[int, int] = (360, 360)) -> None:
        self.target_size = target_size
        self.last_homography: np.ndarray | None = None

    def estimate_homography(self, frame: np.ndarray) -> np.ndarray | None:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return self.last_homography

        min_area = self.target_size[0] * self.target_size[1] * 0.05
        largest_area = 0.0
        best_approx = None
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            approx = cv2.approxPolyDP(cnt, 0.02 * cv2.arcLength(cnt, True), True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                _, _, w, h = cv2.boundingRect(approx)
                if h > 0 and 0.7 < (w / float(h)) < 1.3 and area > largest_area:
                    largest_area = area
                    best_approx = approx

        if best_approx is None:
            return self.last_homography

        rect = best_approx.reshape(4, 2)
        s = rect.sum(axis=1)
        diff = np.diff(rect, axis=1)
        ordered = np.array(
            [rect[np.argmin(s)], rect[np.argmin(diff)], rect[np.argmax(s)], rect[np.argmax(diff)]],
            dtype=np.float32,
        )
        w_t, h_t = self.target_size
        dst = np.array([[0, 0], [w_t - 1, 0], [w_t - 1, h_t - 1], [0, h_t - 1]], dtype=np.float32)
        self.last_homography = cv2.getPerspectiveTransform(ordered, dst)
        return self.last_homography

    def rectify(self, frame: np.ndarray) -> np.ndarray | None:
        h_mat = self.estimate_homography(frame)
        if h_mat is None:
            return None
        return cv2.warpPerspective(frame, h_mat, self.target_size)
