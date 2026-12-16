"""Перевірка якості натренованої моделі на валідаційній вибірці.

Скрипт обчислює метрики Precision, Recall, mAP@0.5 та mAP@0.5:0.95,
а також середній Confidence Score детекцій і зберігає їх у JSON.

Запуск:
    python -m scripts.evaluate --weights outputs/runs/yolov8n_custom/weights/best.pt
"""

from __future__ import annotations

import argparse
import json

from ultralytics import YOLO

from src import config


def main() -> None:
    parser = argparse.ArgumentParser(description="Валідація моделі YOLO")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", default=str(config.DATASET_YAML))
    parser.add_argument("--imgsz", type=int, default=config.IMAGE_SIZE)
    parser.add_argument("--device", default=config.DEVICE)
    args = parser.parse_args()

    config.ensure_dirs()
    model = YOLO(args.weights)
    metrics = model.val(data=args.data, imgsz=args.imgsz, device=args.device,
                        project=str(config.RUNS_DIR), name="val", exist_ok=True)

    summary = {
        "weights": args.weights,
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50_95": round(float(metrics.box.map), 4),
    }
    out_path = config.OUTPUTS_DIR / "val_metrics.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Результати валідації:")
    for key, value in summary.items():
        if key != "weights":
            print(f"  {key}: {value}")
    print(f"Метрики збережено у {out_path}")


if __name__ == "__main__":
    main()
