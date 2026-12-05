from __future__ import annotations

from __future__ import annotations

from dataclasses import dataclass
from math import ceil

import numpy as np


@dataclass
class Detection:
    box: np.ndarray
    confidence: float
    class_id: int
    class_name: str
    appearance: np.ndarray | None = None


class YoloDetector:
    VISDRONE_MODEL = "visdrone-yolo26n"
    VISDRONE_REPO = "dronefreak/visdrone-yolo26n"

    def __init__(self, weights: str, image_size: int = 960, device: str = "",
                 tiled: bool = False, tile_overlap: float = 0.20,
                 vehicle_only: bool = False):
        from ultralytics import YOLO

        if not weights.strip():
            raise ValueError("Вкажіть назву або шлях до ваг YOLO.")
        if weights.strip().lower() == self.VISDRONE_MODEL:
            try:
                from huggingface_hub import hf_hub_download
            except ImportError as exc:
                raise RuntimeError("Для автоматичного завантаження моделі VisDrone встановіть huggingface_hub.") from exc
            weights = hf_hub_download(repo_id=self.VISDRONE_REPO, filename="best.pt")
        self.model = YOLO(weights)
        self.image_size = image_size
        self.device = device.strip() or None
        self.names = self.model.names
        self.tiled = tiled
        self.tile_overlap = min(0.45, max(0.05, tile_overlap))
        self.vehicle_only = vehicle_only

    @staticmethod
    def _tile_starts(length: int, count: int, overlap: float) -> tuple[list[int], int]:
        tile_size = min(length, int(ceil(length / (count - (count - 1) * overlap))))
        step = max(1, int(round(tile_size * (1.0 - overlap))))
        last = max(0, length - tile_size)
        starts = list(range(0, last + 1, step))
        if not starts or starts[-1] != last:
            starts.append(last)
        return starts, tile_size

    def _make_tiles(self, frame: np.ndarray):
        height, width = frame.shape[:2]
        x_starts, tile_width = self._tile_starts(width, 2, self.tile_overlap)
        y_starts, tile_height = self._tile_starts(height, 2, self.tile_overlap)
        tiles = []
        for y in y_starts:
            for x in x_starts:
                crop = frame[y:y + tile_height, x:x + tile_width]
                tiles.append((crop, x, y))
        return tiles

    @staticmethod
    def _box_iou(a: np.ndarray, b: np.ndarray) -> float:
        x1, y1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
        x2, y2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
        intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
        area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
        return intersection / max(1e-9, area_a + area_b - intersection)

    def _remove_tile_duplicates(self, detections: list[Detection], threshold: float) -> list[Detection]:
        kept = []
        for class_id in {d.class_id for d in detections}:
            pending = sorted(
                (d for d in detections if d.class_id == class_id),
                key=lambda d: d.confidence,
                reverse=True,
            )
            selected = []
            while pending:
                best = pending.pop(0)
                selected.append(best)
                pending = [d for d in pending if self._box_iou(best.box, d.box) <= threshold]
            kept.extend(selected)
        return sorted(kept, key=lambda d: d.confidence, reverse=True)

    def _predict_one(self, image: np.ndarray, offset_x: int, offset_y: int,
                     confidence: float, iou_threshold: float) -> list[Detection]:
        result = self.model.predict(
            source=image,
            imgsz=self.image_size,
            conf=confidence,
            iou=iou_threshold,
            device=self.device,
            verbose=False,
        )[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []
        xyxy = result.boxes.xyxy.detach().cpu().numpy()
        scores = result.boxes.conf.detach().cpu().numpy()
        classes = result.boxes.cls.detach().cpu().numpy().astype(int)
        detections = []
        for box, score, class_id in zip(xyxy, scores, classes):
            mapped = box.astype(np.float32)
            mapped[[0, 2]] += offset_x
            mapped[[1, 3]] += offset_y
            name = self.names.get(int(class_id), str(class_id)) if isinstance(self.names, dict) else self.names[int(class_id)]
            if self.vehicle_only and str(name).lower() not in {
                "bicycle", "car", "motorcycle", "motor", "bus", "truck", "van",
                "tricycle", "awning-tricycle"
            }:
                continue
            x1, y1, x2, y2 = [int(round(value)) for value in box]
            x1, x2 = max(0, x1), min(image.shape[1], x2)
            y1, y2 = max(0, y1), min(image.shape[0], y2)
            appearance = None
            if x2 - x1 >= 12 and y2 - y1 >= 12:
                import cv2
                crop = image[y1:y2, x1:x2]
                hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                hist = cv2.calcHist([hsv], [0, 1], None, [8, 8], [0, 180, 0, 256])
                cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
                appearance = hist.reshape(-1).astype(np.float32)
            detections.append(Detection(mapped, float(score), int(class_id), str(name), appearance))
        return detections

    def detect(self, frame: np.ndarray, confidence: float = 0.20,
               iou_threshold: float = 0.50) -> list[Detection]:
        if not self.tiled:
            return self._predict_one(frame, 0, 0, confidence, iou_threshold)
        detections = []
        for crop, offset_x, offset_y in self._make_tiles(frame):
            detections.extend(
                self._predict_one(crop, offset_x, offset_y, confidence, iou_threshold)
            )
        return self._remove_tile_duplicates(detections, threshold=max(iou_threshold, 0.50))

