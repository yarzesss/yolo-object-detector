"""Допоміжні функції: малювання обмежувальних рамок і збереження звітів."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from src import config


def class_color(class_id: int) -> tuple:
    """Повертає сталий колір рамки для конкретного класу."""
    return config.PALETTE[class_id % len(config.PALETTE)]


def draw_detections(image: np.ndarray, detections: Iterable[dict]) -> np.ndarray:
    """Накладає на зображення обмежувальні рамки та підписи.

    detections — послідовність словників з ключами
    class_id, class_name, confidence, box (x1, y1, x2, y2).
    """
    annotated = image.copy()
    for det in detections:
        x1, y1, x2, y2 = (int(v) for v in det["box"])
        color = class_color(det["class_id"])
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, config.BOX_THICKNESS)

        label = f"{det['class_name']} {det['confidence']:.2f}"
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, config.FONT_SCALE, 1)
        top = max(y1 - text_h - baseline, 0)
        cv2.rectangle(annotated, (x1, top), (x1 + text_w + 4, top + text_h + baseline),
                      color, thickness=-1)
        cv2.putText(annotated, label, (x1 + 2, top + text_h),
                    cv2.FONT_HERSHEY_SIMPLEX, config.FONT_SCALE, (255, 255, 255), 1,
                    cv2.LINE_AA)
    return annotated


def result_to_detections(result, names: dict) -> list:
    """Перетворює результат Ultralytics у звичайний список словників."""
    detections = []
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return detections
    for box in boxes:
        class_id = int(box.cls[0])
        detections.append({
            "class_id": class_id,
            "class_name": names.get(class_id, str(class_id)),
            "confidence": round(float(box.conf[0]), 4),
            "box": [round(float(v), 1) for v in box.xyxy[0].tolist()],
        })
    return detections


def save_report(path: Path, payload: dict) -> None:
    """Зберігає звіт про детекцію у форматі JSON (кодування UTF-8)."""
    payload = dict(payload)
    payload["generated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
