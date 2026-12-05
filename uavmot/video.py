from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .motion import CameraMotionEstimator, MotionEstimate
from .tracker import AdaptiveTracker


def process_video(input_path: str, output_path: str, csv_path: str, detector,
                  tracker: AdaptiveTracker, confidence: float = 0.15,
                  detector_iou: float = 0.50, image_size: int = 960,
                  diagnostic_overlay: bool = True,
                  camera_motion_compensation: bool = True, progress_callback=None):
    capture = cv2.VideoCapture(input_path)
    if not capture.isOpened():
        raise ValueError("Не вдалося відкрити відеофайл.")
    fps = float(capture.get(cv2.CAP_PROP_FPS)) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        capture.release()
        raise ValueError("Не вдалося створити вихідне відео. Перевірте кодек або шлях.")

    motion_estimator = CameraMotionEstimator()
    previous_frame = None
    previous_boxes = []
    frame_number = 0
    rows = []
    total_detections = 0
    frames_with_detections = 0
    trails = defaultdict(lambda: deque(maxlen=24))
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            raw_frame = frame.copy()
            detections = detector.detect(frame, confidence=confidence, iou_threshold=detector_iou)
            total_detections += len(detections)
            frames_with_detections += int(bool(detections))
            if camera_motion_compensation:
                motion = motion_estimator.estimate(previous_frame, frame, previous_boxes)
                motion_label = "GMC: on" if motion.reliable else "GMC: fallback"
            else:
                motion = MotionEstimate(None, False, 0.0, 0.0, 0)
                motion_label = "GMC: off"
            tracks = tracker.update(detections, motion)
            active_boxes = []
            active_count = sum(track.status == "active" for track in tracks)
            lost_count = sum(track.status == "lost" for track in tracks)
            if diagnostic_overlay:
                for detection in detections:
                    x1, y1, x2, y2 = [int(round(v)) for v in detection.box]
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 150, 20), 1)
                    cv2.putText(
                        frame, f"DET {detection.class_name} {detection.confidence:.2f}",
                        (x1, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.42, (255, 150, 20), 1, cv2.LINE_AA,
                    )
            for track in tracks:
                box = track.box
                x1, y1, x2, y2 = [int(round(v)) for v in box]
                x1, x2 = max(0, x1), min(width - 1, x2)
                y1, y2 = max(0, y1), min(height - 1, y2)
                if track.status == "active":
                    active_boxes.append(tuple(map(float, box)))
                    color = (70, 220, 70)
                    center = (int((x1 + x2) / 2), int((y1 + y2) / 2))
                    trails[track.track_id].append(center)
                    if len(trails[track.track_id]) > 1:
                        points = np.asarray(trails[track.track_id], dtype=np.int32).reshape(-1, 1, 2)
                        cv2.polylines(frame, [points], False, color, 2, cv2.LINE_AA)
                else:
                    color = (0, 180, 255)
                label = f"ID {track.track_id} | {track.class_name}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, color, 2, cv2.LINE_AA)
                if track.status == "active":
                    rows.append({
                        "frame": frame_number,
                        "track_id": track.track_id,
                        "class_id": track.class_id,
                        "class_name": track.class_name,
                        "confidence": round(track.confidence, 5),
                        "x1": round(float(box[0]), 2), "y1": round(float(box[1]), 2),
                        "x2": round(float(box[2]), 2), "y2": round(float(box[3]), 2),
                    })
            hud = f"det: {len(detections)} | active: {active_count} | lost: {lost_count} | {motion_label}"
            cv2.rectangle(frame, (7, 6), (min(width - 1, 590), 38), (15, 20, 25), -1)
            cv2.putText(frame, hud, (14, 29), cv2.FONT_HERSHEY_SIMPLEX,
                        0.62, (255, 255, 255), 2, cv2.LINE_AA)
            writer.write(frame)
            previous_frame = raw_frame
            previous_boxes = active_boxes
            frame_number += 1
            if progress_callback and total > 0:
                progress_callback(min(frame_number / total, 1.0))
    finally:
        capture.release()
        writer.release()

    columns = ["frame", "track_id", "class_id", "class_name", "confidence", "x1", "y1", "x2", "y2"]
    pd.DataFrame(rows, columns=columns).to_csv(csv_path, index=False)
    return {
        "frames": frame_number,
        "fps": fps,
        "width": width,
        "height": height,
        "tracks": len({row["track_id"] for row in rows}),
        "rows": len(rows),
        "detections": total_detections,
        "frames_with_detections": frames_with_detections,
    }

