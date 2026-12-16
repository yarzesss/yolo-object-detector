# YOLO Object Detector

Навчальний проєкт: система виявлення об'єктів (Object Detection) мовою Python
із використанням архітектури нейронних мереж **YOLO** (Ultralytics YOLOv8).

Виконано в межах навчальної практики, спеціальність F2 «Інженерія програмного
забезпечення», ТНТУ імені Івана Пулюя, 2026 р.

## Можливості

* підготовка та перевірка набору даних у форматі YOLO (`src/prepare_dataset.py`);
* донавчання (fine-tuning) моделі YOLOv8n на власному наборі даних (`src/train.py`);
* виявлення об'єктів на зображеннях, у каталогах зображень і у відеофайлах
  (`src/detect.py`);
* накладання обмежувальних рамок із назвою класу та Confidence Score
  (`src/utils.py`);
* збереження результатів детекції у форматі JSON;
* обчислення метрик Precision, Recall, mAP@0.5, mAP@0.5:0.95
  (`scripts/evaluate.py`).

## Структура проєкту

```
yolo-object-detector/
├── data/dataset.yaml        # опис набору даних (формат Ultralytics / Roboflow)
├── samples/                 # тестові зображення
├── src/
│   ├── config.py            # шляхи та гіперпараметри
│   ├── prepare_dataset.py   # підготовка і перевірка набору даних
│   ├── train.py             # донавчання моделі
│   ├── detect.py            # інференс і візуалізація результатів
│   └── utils.py             # малювання рамок, формування звітів
├── scripts/evaluate.py      # валідація моделі
├── outputs/                 # результати запусків (ваги, графіки, детекції)
├── requirements.txt
└── README.md
```

## Встановлення

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

## Використання

Підготовка набору даних (завантажується автоматично, якщо його немає):

```bash
python -m src.prepare_dataset
```

Донавчання моделі:

```bash
python -m src.train                          # параметри за замовчуванням
python -m src.train --epochs 30 --imgsz 640 --device 0   # на GPU
```

Виявлення об'єктів:

```bash
python -m src.detect --source samples/cafe_terrace.jpg
python -m src.detect --source samples/ --conf 0.4
python -m src.detect --source video.mp4 \
       --weights outputs/runs/yolov8n_custom/weights/best.pt
```

Валідація моделі:

```bash
python -m scripts.evaluate --weights outputs/runs/yolov8n_custom/weights/best.pt
```

## Власний набір даних

Проєкт працює з будь-яким набором даних у форматі YOLO. Найпростіше підготувати
його у сервісі [Roboflow](https://roboflow.com/) і експортувати у форматі
**YOLOv8 / PyTorch TXT**, після чого вказати шлях до нього у `data/dataset.yaml`:

```yaml
path: ../datasets/my-dataset
train: images/train
val: images/valid
names:
  0: first_class
  1: second_class
```

## Результати

Модель YOLOv8n, донавчена протягом 15 епох (розмір входу 416, batch 8, AdamW,
lr0 = 0.001) на процесорі:

| Метрика | Значення |
|---|---|
| Precision | 0.694 |
| Recall | 0.550 |
| mAP@0.5 | 0.628 |
| mAP@0.5:0.95 | 0.452 |
| Час інференсу | ~40 мс на зображення (CPU) |

## Використані технології

Python 3.11, PyTorch, Ultralytics YOLOv8, OpenCV, PyYAML, Git / GitHub.
