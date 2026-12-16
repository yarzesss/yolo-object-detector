"""Налаштування проєкту «Система виявлення об'єктів на основі YOLO».

Усі шляхи та гіперпараметри зібрано в одному модулі, щоб їх можна було
змінювати без редагування коду тренування та інференсу.
"""

from pathlib import Path

# --- Каталоги проєкту -------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
SAMPLES_DIR = ROOT_DIR / "samples"
OUTPUTS_DIR = ROOT_DIR / "outputs"
RUNS_DIR = OUTPUTS_DIR / "runs"
DETECT_DIR = OUTPUTS_DIR / "detect"

# --- Датасет ----------------------------------------------------------------
# Файл опису датасету у форматі Ultralytics (такий самий формат віддає Roboflow
# під час експорту "YOLOv8 / PyTorch TXT").
DATASET_YAML = DATA_DIR / "dataset.yaml"

# --- Модель і гіперпараметри тренування -------------------------------------
BASE_MODEL = "yolov8n.pt"   # попередньо натренована модель (pre-trained)
EPOCHS = 15                 # кількість епох донавчання
IMAGE_SIZE = 416            # розмір сторони вхідного зображення, пікселів
BATCH_SIZE = 8              # розмір батча
LEARNING_RATE = 0.001       # початкова швидкість навчання
OPTIMIZER = "AdamW"
SEED = 42
DEVICE = "cpu"              # "0" — тренування на GPU, "cpu" — на процесорі
WORKERS = 2
EXPERIMENT_NAME = "yolov8n_custom"

# --- Параметри інференсу ----------------------------------------------------
CONF_THRESHOLD = 0.25       # мінімальний Confidence Score
IOU_THRESHOLD = 0.45        # поріг NMS (Non-Maximum Suppression)
BOX_THICKNESS = 2
FONT_SCALE = 0.5

# Кольори рамок (BGR) підбираються за індексом класу з цієї палітри.
PALETTE = [
    (56, 56, 255), (151, 157, 255), (31, 112, 255), (29, 178, 255),
    (49, 210, 207), (10, 249, 72), (23, 204, 146), (134, 219, 61),
    (52, 147, 26), (187, 212, 0), (168, 153, 44), (255, 194, 0),
    (147, 69, 52), (255, 115, 100), (236, 24, 0), (255, 56, 132),
    (133, 0, 82), (255, 56, 203), (200, 149, 255), (199, 55, 255),
]


def ensure_dirs() -> None:
    """Створює каталоги для результатів, якщо їх ще немає."""
    for directory in (OUTPUTS_DIR, RUNS_DIR, DETECT_DIR, SAMPLES_DIR):
        directory.mkdir(parents=True, exist_ok=True)
