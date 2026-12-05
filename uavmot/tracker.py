from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .detector import Detection
from .motion import MotionEstimate

VEHICLE_CLASS_NAMES = {
    "bicycle", "car", "motorcycle", "motor", "bus", "truck", "van",
    "tricycle", "awning-tricycle",
}


def _xyxy_to_measurement(box: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = map(float, box)
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, max(1.0, x2 - x1), max(1.0, y2 - y1)], dtype=np.float64)


def _measurement_to_box(z: np.ndarray) -> np.ndarray:
    cx, cy, width, height = z[:4]
    width, height = max(1.0, float(width)), max(1.0, float(height))
    return np.array([cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2], dtype=np.float32)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    x2, y2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    return intersection / max(1e-9, area_a + area_b - intersection)


@dataclass
class Track:
    track_id: int
    class_id: int
    class_name: str
    state: np.ndarray
    covariance: np.ndarray
    confidence: float
    hits: int = 1
    age: int = 1
    missed: int = 0
    status: str = "tentative"
    last_box: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float32))
    appearance: np.ndarray | None = None

    @classmethod
    def from_detection(cls, track_id: int, detection: Detection):
        state = np.zeros(8, dtype=np.float64)
        state[:4] = _xyxy_to_measurement(detection.box)
        covariance = np.diag([10.0, 10.0, 10.0, 10.0, 100.0, 100.0, 100.0, 100.0])
        appearance = detection.appearance.copy() if detection.appearance is not None else None
        return cls(track_id, detection.class_id, detection.class_name, state, covariance,
                   detection.confidence, last_box=detection.box.copy(), appearance=appearance)

    @property
    def box(self) -> np.ndarray:
        return _measurement_to_box(self.state[:4])

    def compensate_camera(self, matrix: np.ndarray):
        linear, translation = matrix[:, :2], matrix[:, 2]
        center = linear @ self.state[:2] + translation
        velocity = linear @ self.state[4:6]
        scale = float(np.sqrt(abs(np.linalg.det(linear))))
        if not np.isfinite(scale) or scale < 0.2 or scale > 5.0:
            return
        self.state[:2] = center
        self.state[2:4] *= scale
        self.state[4:6] = velocity
        self.state[6:8] *= scale
        transform = np.eye(8)
        transform[:2, :2] = linear
        transform[2, 2] = transform[3, 3] = scale
        transform[4:6, 4:6] = linear
        transform[6, 6] = transform[7, 7] = scale
        self.covariance = transform @ self.covariance @ transform.T

    def predict(self):
        transition = np.eye(8)
        transition[0, 4] = transition[1, 5] = 1.0
        transition[2, 6] = transition[3, 7] = 1.0
        process_noise = np.diag([1.0, 1.0, 1.0, 1.0, 4.0, 4.0, 2.0, 2.0])
        self.state = transition @ self.state
        self.covariance = transition @ self.covariance @ transition.T + process_noise
        self.state[2:4] = np.maximum(self.state[2:4], 1.0)
        self.age += 1

    def update(self, detection: Detection):
        observation = np.zeros((4, 8), dtype=np.float64)
        observation[:, :4] = np.eye(4)
        measurement_noise = np.diag([4.0, 4.0, 8.0, 8.0])
        z = _xyxy_to_measurement(detection.box)
        innovation = z - observation @ self.state
        innovation_cov = observation @ self.covariance @ observation.T + measurement_noise
        gain = self.covariance @ observation.T @ np.linalg.inv(innovation_cov)
        self.state = self.state + gain @ innovation
        self.covariance = (np.eye(8) - gain @ observation) @ self.covariance
        self.confidence = detection.confidence
        self.class_id, self.class_name = detection.class_id, detection.class_name
        self.hits += 1
        self.missed = 0
        self.last_box = detection.box.copy()
        if detection.appearance is not None:
            if self.appearance is None:
                self.appearance = detection.appearance.copy()
            else:
                self.appearance = 0.85 * self.appearance + 0.15 * detection.appearance
                total = float(self.appearance.sum())
                if total > 0:
                    self.appearance /= total


class AdaptiveTracker:
    def __init__(self, max_lost: int = 30, min_hits: int = 2,
                 high_confidence: float = 0.45, low_confidence: float = 0.10,
                 match_threshold: float = 0.90, max_center_distance: float = 4.0):
        self.max_lost = max_lost
        self.min_hits = min_hits
        self.high_confidence = high_confidence
        self.low_confidence = low_confidence
        self.match_threshold = match_threshold
        self.max_center_distance = max_center_distance
        self.tracks: list[Track] = []
        self.next_id = 1

    @staticmethod
    def _center_distance(track_box: np.ndarray, detection_box: np.ndarray) -> float:
        a = _xyxy_to_measurement(track_box)
        b = _xyxy_to_measurement(detection_box)
        scale = max(12.0, float(np.hypot(a[2], a[3])))
        return float(np.hypot(a[0] - b[0], a[1] - b[1]) / scale)

    def _cost(self, track: Track, detection: Detection, motion: MotionEstimate) -> float:
        same_vehicle_family = (
            track.class_name.lower() in VEHICLE_CLASS_NAMES
            and detection.class_name.lower() in VEHICLE_CLASS_NAMES
        )
        if track.class_id != detection.class_id and not same_vehicle_family:
            return 1e6
        iou_cost = 1.0 - _iou(track.box, detection.box)
        distance = self._center_distance(track.box, detection.box)
        if distance > self.max_center_distance:
            return 1e6
        # Reliable strong camera motion reduces IoU influence and favors the corrected center prediction.
        score = motion.motion_score if motion.reliable else 0.0
        iou_weight = 0.55 - 0.20 * score
        distance_weight = 0.45 + 0.20 * score
        confidence_penalty = 0.10 * (1.0 - detection.confidence)
        geometry = iou_weight * iou_cost + distance_weight * min(1.0, distance / self.max_center_distance)
        appearance_penalty = 0.0
        if track.appearance is not None and detection.appearance is not None:
            coefficient = float(np.sqrt(np.maximum(track.appearance, 0) * np.maximum(detection.appearance, 0)).sum())
            appearance_distance = float(np.sqrt(max(0.0, 1.0 - min(1.0, coefficient))))
            # Color similarity is a weak cue for nearby tracks and a stronger cue during lost-track recovery.
            appearance_weight = 0.08 if track.status == "active" else 0.22
            appearance_penalty = appearance_weight * appearance_distance
            geometry *= 1.0 - appearance_weight
        return geometry + appearance_penalty + confidence_penalty

    def _associate(self, tracks: list[Track], detections: list[Detection], motion: MotionEstimate):
        if not tracks or not detections:
            return [], list(range(len(tracks))), list(range(len(detections)))
        costs = np.array([[self._cost(track, detection, motion) for detection in detections]
                          for track in tracks], dtype=np.float64)
        rows, cols = linear_sum_assignment(costs)
        matches = [(int(r), int(c)) for r, c in zip(rows, cols)
                   if costs[r, c] <= self.match_threshold]
        matched_tracks = {r for r, _ in matches}
        matched_detections = {c for _, c in matches}
        return matches, [i for i in range(len(tracks)) if i not in matched_tracks], \
            [i for i in range(len(detections)) if i not in matched_detections]

    def update(self, detections: list[Detection], motion: MotionEstimate) -> list[Track]:
        if motion.reliable and motion.matrix is not None:
            for track in self.tracks:
                track.compensate_camera(motion.matrix)
        for track in self.tracks:
            track.predict()

        high = [d for d in detections if d.confidence >= self.high_confidence]
        low = [d for d in detections if self.low_confidence <= d.confidence < self.high_confidence]
        active_pool = [t for t in self.tracks if t.status in {"active", "tentative", "lost"}]
        matches1, unmatched_track_indices, unmatched_high_indices = self._associate(active_pool, high, motion)
        for ti, di in matches1:
            track = active_pool[ti]
            track.update(high[di])
            track.status = "active" if track.hits >= self.min_hits else "tentative"

        unmatched_tracks = [active_pool[i] for i in unmatched_track_indices]
        low_pool = [t for t in unmatched_tracks if t.status != "tentative"]
        matches2, _, _ = self._associate(low_pool, low, motion)
        matched_low_tracks = set()
        for ti, di in matches2:
            track = low_pool[ti]
            track.update(low[di])
            track.status = "active" if track.hits >= self.min_hits else "tentative"
            matched_low_tracks.add(low_pool[ti].track_id)

        matched_track_ids = {active_pool[ti].track_id for ti, _ in matches1} | matched_low_tracks
        for track in self.tracks:
            if track.track_id not in matched_track_ids:
                track.missed += 1
                if track.status == "active":
                    track.status = "lost"
                elif track.status == "tentative":
                    track.status = "lost"

        for di in unmatched_high_indices:
            detection = high[di]
            new_track = Track.from_detection(self.next_id, detection)
            self.next_id += 1
            self.tracks.append(new_track)

        retained = []
        for track in self.tracks:
            if track.missed > self.max_lost:
                continue
            if track.hits < self.min_hits and track.missed > 0:
                continue
            if track.status == "tentative" and track.hits >= self.min_hits:
                track.status = "active"
            retained.append(track)
        self.tracks = retained
        return [track for track in self.tracks if track.status in {"active", "lost"}]

