"""Етап 1. Підготовка та перевірка набору даних у форматі YOLO.

Скрипт завантажує набір даних (якщо його ще немає на диску), перевіряє
структуру каталогів images/ та labels/, підраховує кількість зображень,
анотацій і об'єктів кожного класу та зберігає короткий звіт у JSON.

Формат анотації YOLO: один рядок на об'єкт
    <class_id> <x_center> <y_center> <width> <height>
де всі координати нормовані до діапазону [0, 1].

Запуск:
    python -m src.prepare_dataset
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import yaml

from src import config


def load_dataset_config(path: Path) -> dict:
    """Читає YAML-опис набору даних."""
    with open(path, "r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def download_if_needed(dataset_cfg: dict) -> Path:
    """Завантажує набір даних засобами Ultralytics, якщо його немає локально."""
    from ultralytics.data.utils import check_det_dataset

    checked = check_det_dataset(str(config.DATASET_YAML))
    return Path(checked["path"])


def split_statistics(images_dir: Path, labels_dir: Path, names: dict) -> dict:
    """Підраховує статистику однієї вибірки (train або val)."""
    image_files = sorted(
        p for p in images_dir.rglob("*")
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )
    class_counter: Counter = Counter()
    boxes_total = 0
    without_label = 0

    for image_path in image_files:
        label_path = labels_dir / (image_path.stem + ".txt")
        if not label_path.exists():
            without_label += 1
            continue
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            class_counter[int(parts[0])] += 1
            boxes_total += 1

    return {
        "images": len(image_files),
        "boxes": boxes_total,
        "images_without_labels": without_label,
        "per_class": {names.get(k, str(k)): v for k, v in sorted(class_counter.items())},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Підготовка датасету для YOLO")
    parser.add_argument("--yaml", default=str(config.DATASET_YAML),
                        help="шлях до YAML-опису набору даних")
    args = parser.parse_args()

    config.ensure_dirs()
    dataset_cfg = load_dataset_config(Path(args.yaml))
    root = download_if_needed(dataset_cfg)
    names = dataset_cfg.get("names", {})

    report = {"dataset": str(root), "classes": len(names), "splits": {}}
    for split in ("train", "val"):
        rel = dataset_cfg.get(split)
        if not rel:
            continue
        images_dir = (root / rel).resolve()
        labels_dir = Path(str(images_dir).replace("images", "labels"))
        if not images_dir.exists():
            print(f"[!] Вибірку '{split}' не знайдено: {images_dir}")
            continue
        report["splits"][split] = split_statistics(images_dir, labels_dir, names)

    out_path = config.OUTPUTS_DIR / "dataset_report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Набір даних: {report['dataset']}")
    print(f"Кількість класів: {report['classes']}")
    for split, stats in report["splits"].items():
        print(f"  {split}: зображень — {stats['images']}, "
              f"розмічених об'єктів — {stats['boxes']}")
    print(f"Звіт збережено у {out_path}")


if __name__ == "__main__":
    main()
