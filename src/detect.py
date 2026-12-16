"""Етап 2. Інференс: виявлення об'єктів на зображеннях та у відео.

Скрипт приймає шлях до зображення, відеофайлу або каталогу із
зображеннями, виконує детекцію обраною моделлю, накладає обмежувальні
рамки (bounding boxes) з назвою класу та Confidence Score і зберігає
оброблені медіафайли та JSON-звіт у каталозі outputs/detect/.

Запуск:
    python -m src.detect --source samples/street.jpg
    python -m src.detect --source samples/ --conf 0.4
    python -m src.detect --source video.mp4 --weights outputs/runs/yolov8n_custom/weights/best.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

from src import config
from src.utils import draw_detections, result_to_detections, save_report

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Виявлення об'єктів моделлю YOLO")
    parser.add_argument("--source", required=True,
                        help="зображення, відео або каталог із зображеннями")
    parser.add_argument("--weights", default=config.BASE_MODEL,
                        help="файл ваг моделі (.pt)")
    parser.add_argument("--conf", type=float, default=config.CONF_THRESHOLD)
    parser.add_argument("--iou", type=float, default=config.IOU_THRESHOLD)
    parser.add_argument("--out", default=str(config.DETECT_DIR))
    return parser.parse_args()


def collect_sources(source: Path) -> list:
    """Повертає список файлів, які потрібно обробити."""
    if source.is_dir():
        return sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if source.suffix.lower() in IMAGE_SUFFIXES | VIDEO_SUFFIXES:
        return [source]
    raise ValueError(f"Непідтримуваний тип джерела: {source}")


def process_image(model: YOLO, path: Path, out_dir: Path, args) -> dict:
    """Обробляє одне зображення та зберігає результат."""
    image = cv2.imread(str(path))
    if image is None:
        raise OSError(f"Не вдалося прочитати зображення: {path}")

    result = model.predict(source=image, conf=args.conf, iou=args.iou, verbose=False)[0]
    detections = result_to_detections(result, model.names)
    annotated = draw_detections(image, detections)

    out_path = out_dir / f"{path.stem}_detected{path.suffix}"
    cv2.imwrite(str(out_path), annotated)
    print(f"  {path.name}: знайдено об'єктів — {len(detections)} -> {out_path.name}")
    return {"source": path.name, "output": out_path.name,
            "objects": len(detections), "detections": detections}


def process_video(model: YOLO, path: Path, out_dir: Path, args) -> dict:
    """Обробляє відеофайл покадрово та зберігає нове відео з рамками."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise OSError(f"Не вдалося відкрити відео: {path}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_path = out_dir / f"{path.stem}_detected.mp4"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))

    frames = 0
    objects_total = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            result = model.predict(source=frame, conf=args.conf, iou=args.iou,
                                   verbose=False)[0]
            detections = result_to_detections(result, model.names)
            writer.write(draw_detections(frame, detections))
            frames += 1
            objects_total += len(detections)
            if frames % 25 == 0:
                print(f"  оброблено кадрів: {frames}")
    finally:
        capture.release()
        writer.release()

    print(f"  {path.name}: кадрів — {frames}, виявлень — {objects_total}")
    return {"source": path.name, "output": out_path.name,
            "frames": frames, "objects": objects_total}


def main() -> None:
    args = parse_args()
    config.ensure_dirs()

    source = Path(args.source)
    if not source.exists():
        sys.exit(f"Джерело не знайдено: {source}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Модель: {args.weights}; поріг впевненості: {args.conf}")
    model = YOLO(args.weights)

    items = []
    for item in collect_sources(source):
        if item.suffix.lower() in VIDEO_SUFFIXES:
            items.append(process_video(model, item, out_dir, args))
        else:
            items.append(process_image(model, item, out_dir, args))

    save_report(out_dir / "detections.json", {
        "weights": args.weights,
        "conf_threshold": args.conf,
        "iou_threshold": args.iou,
        "items": items,
    })
    print(f"Звіт збережено у {out_dir / 'detections.json'}")


if __name__ == "__main__":
    main()
