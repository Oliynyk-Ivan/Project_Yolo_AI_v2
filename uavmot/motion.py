from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class MotionEstimate:
    matrix: np.ndarray | None
    reliable: bool
    inlier_ratio: float
    motion_score: float
    matches: int


class CameraMotionEstimator:
    """Estimate background motion from the previous frame to the current frame."""

    def __init__(self, max_features: int = 1200, min_matches: int = 12,
                 min_inlier_ratio: float = 0.25, ransac_threshold: float = 3.0):
        self.detector = cv2.ORB_create(nfeatures=max_features, fastThreshold=12)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.min_matches = min_matches
        self.min_inlier_ratio = min_inlier_ratio
        self.ransac_threshold = ransac_threshold

    @staticmethod
    def _gray_without_objects(frame: np.ndarray, boxes: list[tuple[float, float, float, float]] | None):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if not boxes:
            return gray
        mask = np.full(gray.shape, 255, dtype=np.uint8)
        h, w = gray.shape[:2]
        for x1, y1, x2, y2 in boxes:
            pad_x = max(2, int((x2 - x1) * 0.15))
            pad_y = max(2, int((y2 - y1) * 0.15))
            xa = max(0, int(x1) - pad_x)
            ya = max(0, int(y1) - pad_y)
            xb = min(w, int(x2) + pad_x)
            yb = min(h, int(y2) + pad_y)
            mask[ya:yb, xa:xb] = 0
        return gray, mask

    def estimate(self, previous: np.ndarray | None, current: np.ndarray,
                 previous_boxes: list[tuple[float, float, float, float]] | None = None) -> MotionEstimate:
        identity = np.eye(2, 3, dtype=np.float32)
        if previous is None:
            return MotionEstimate(identity, False, 0.0, 0.0, 0)
        prev_data = self._gray_without_objects(previous, previous_boxes)
        prev_gray, prev_mask = prev_data if isinstance(prev_data, tuple) else (prev_data, None)
        curr_gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
        kp1, des1 = self.detector.detectAndCompute(prev_gray, prev_mask)
        kp2, des2 = self.detector.detectAndCompute(curr_gray, None)
        if des1 is None or des2 is None or len(kp1) < self.min_matches or len(kp2) < self.min_matches:
            return MotionEstimate(identity, False, 0.0, 0.0, 0)

        matches = sorted(self.matcher.match(des1, des2), key=lambda match: match.distance)
        matches = matches[: min(len(matches), 800)]
        if len(matches) < self.min_matches:
            return MotionEstimate(identity, False, 0.0, 0.0, len(matches))

        src = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        matrix, inlier_mask = cv2.estimateAffinePartial2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=self.ransac_threshold,
            maxIters=2000, confidence=0.99, refineIters=10,
        )
        if matrix is None or inlier_mask is None:
            return MotionEstimate(identity, False, 0.0, 0.0, len(matches))

        inlier_ratio = float(inlier_mask.mean())
        determinant = float(np.linalg.det(matrix[:, :2]))
        scale = float(np.sqrt(abs(determinant))) if determinant else 0.0
        tx, ty = float(matrix[0, 2]), float(matrix[1, 2])
        height, width = current.shape[:2]
        normalized_shift = min(1.0, float(np.hypot(tx, ty) / max(1.0, np.hypot(width, height))))
        normalized_scale_change = min(1.0, abs(scale - 1.0))
        motion_score = min(1.0, 3.0 * normalized_shift + normalized_scale_change)
        reliable = (
            len(matches) >= self.min_matches
            and int(inlier_mask.sum()) >= self.min_matches // 2
            and inlier_ratio >= self.min_inlier_ratio
            and 0.7 <= scale <= 1.4
            and np.isfinite(matrix).all()
        )
        return MotionEstimate(matrix.astype(np.float32) if reliable else identity, reliable,
                              inlier_ratio, motion_score if reliable else 0.0, len(matches))

