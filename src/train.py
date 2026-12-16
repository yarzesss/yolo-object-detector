"""Етап 1. Донавчання (fine-tuning) моделі YOLO на власному наборі даних.

Скрипт бере попередньо натреновану модель YOLOv8n, донавчає її на наборі
даних, описаному у data/dataset.yaml, і зберігає ваги та графіки навчання
у каталозі outputs/runs/<ім'я експерименту>/.

Запуск:
    python -m src.train
    python -m src.train --epochs 30 --imgsz 640 --device 0
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime

from ultralytics import YOLO

from src import config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Тренування моделі YOLO")
    parser.add_argument("--model", default=config.BASE_MODEL)
    parser.add_argument("--data", default=str(config.DATASET_YAML))
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--imgsz", type=int, default=config.IMAGE_SIZE)
    parser.add_argument("--batch", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr0", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--device", default=config.DEVICE)
    parser.add_argument("--name", default=config.EXPERIMENT_NAME)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config.ensure_dirs()

    print("=" * 60)
    print("Тренування моделі YOLO")
    print(f"  базова модель : {args.model}")
    print(f"  набір даних   : {args.data}")
    print(f"  епох          : {args.epochs}")
    print(f"  розмір входу  : {args.imgsz}")
    print(f"  розмір батча  : {args.batch}")
    print(f"  пристрій      : {args.device}")
    print("=" * 60)

    started = datetime.now()
    model = YOLO(args.model)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        lr0=args.lr0,
        optimizer=config.OPTIMIZER,
        seed=config.SEED,
        device=args.device,
        workers=config.WORKERS,
        project=str(config.RUNS_DIR),
        name=args.name,
        exist_ok=True,
        plots=True,
        verbose=True,
    )
    duration = (datetime.now() - started).total_seconds()

    metrics = getattr(results, "results_dict", {}) or {}
    summary = {
        "model": args.model,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "optimizer": config.OPTIMIZER,
        "lr0": args.lr0,
        "device": args.device,
        "duration_sec": round(duration, 1),
        "weights": str(config.RUNS_DIR / args.name / "weights" / "best.pt"),
        "metrics": {k: round(float(v), 4) for k, v in metrics.items()
                    if isinstance(v, (int, float))},
    }

    out_path = config.OUTPUTS_DIR / "train_summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nТренування завершено за %.1f с" % duration)
    for key, value in summary["metrics"].items():
        print(f"  {key}: {value}")
    print(f"Найкращі ваги: {summary['weights']}")
    print(f"Підсумок збережено у {out_path}")


if __name__ == "__main__":
    main()
