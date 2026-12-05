"""Evaluate UAV-MOT CSV output against VisDrone MOT ground-truth annotations."""

from __future__ import annotations

import argparse
from pathlib import Path

import motmetrics as mm
import pandas as pd


def read_predictions(path: Path):
    data = pd.read_csv(path)
    required = {"frame", "track_id", "x1", "y1", "x2", "y2"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"У CSV результату немає колонок: {', '.join(sorted(missing))}")
    return data


def read_visdrone_gt(path: Path, classes: set[int] | None):
    data = pd.read_csv(path, header=None)
    if data.shape[1] < 10:
        raise ValueError("Очікується VisDrone MOT GT з 10 колонками без заголовка.")
    data = data.iloc[:, :10].copy()
    data.columns = ["frame", "id", "left", "top", "width", "height", "score", "class", "trunc", "occ"]
    # VisDrone categories 0 and 11 denote ignored regions; predicted CSV uses zero-based frame numbers.
    data = data[(data["id"] >= 0) & (~data["class"].isin([0, 11]))]
    if classes:
        data = data[data["class"].isin(classes)]
    data["frame"] = data["frame"].astype(int) - 1
    data["x1"] = data["left"]
    data["y1"] = data["top"]
    data["x2"] = data["left"] + data["width"]
    data["y2"] = data["top"] + data["height"]
    return data


def main():
    parser = argparse.ArgumentParser(description="Порівняння треків UAV-MOT з розміткою VisDrone MOT.")
    parser.add_argument("ground_truth", type=Path, help="Файл VisDrone MOT GT (10 колонок, без заголовка)")
    parser.add_argument("predictions", type=Path, help="CSV, створений програмою UAV-MOT")
    parser.add_argument("--classes", default="3,4,5,6,7,8,9,10",
                        help="ID категорій VisDrone через кому; для транспортних класів за замовчуванням 3–10")
    parser.add_argument("--iou", type=float, default=0.5, help="Поріг IoU для зіставлення рамок")
    args = parser.parse_args()
    class_ids = {int(value.strip()) for value in args.classes.split(",") if value.strip()}
    gt = read_visdrone_gt(args.ground_truth, class_ids)
    predictions = read_predictions(args.predictions)

    accumulator = mm.MOTAccumulator(auto_id=False)
    frame_ids = sorted(set(gt["frame"].astype(int)) | set(predictions["frame"].astype(int)))
    for frame in frame_ids:
        gt_frame = gt[gt["frame"] == frame]
        pred_frame = predictions[predictions["frame"] == frame]
        gt_boxes = gt_frame[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float)
        pred_boxes = pred_frame[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float)
        gt_boxes[:, 2:] -= gt_boxes[:, :2]
        pred_boxes[:, 2:] -= pred_boxes[:, :2]
        distances = mm.distances.iou_matrix(gt_boxes, pred_boxes, max_iou=args.iou)
        accumulator.update(
            gt_frame["id"].astype(int).tolist(),
            pred_frame["track_id"].astype(int).tolist(),
            distances,
        )

    metrics = ["num_frames", "mota", "motp", "idf1", "num_switches", "num_fragmentations",
               "mostly_tracked", "mostly_lost"]
    summary = mm.metrics.create().compute(accumulator, metrics=metrics, name="UAV-MOT")
    print(mm.io.render_summary(summary, formatters=mm.metrics.create().formatters, namemap={
        "num_frames": "Кадрів", "mota": "MOTA", "motp": "MOTP",
        "idf1": "IDF1", "num_switches": "Зміни ID", "num_fragmentations": "Фрагментації",
        "mostly_tracked": "Переважно відстежено", "mostly_lost": "Переважно втрачено",
    }))


if __name__ == "__main__":
    main()
