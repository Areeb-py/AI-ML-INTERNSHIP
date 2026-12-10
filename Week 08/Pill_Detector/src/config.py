import os
from pathlib import Path

# Offline mode: Ultralytics sends no usage statistics and downloads nothing by itself.
# Must be set before 'ultralytics' is imported, so every script imports config first.
os.environ.setdefault("YOLO_OFFLINE", "1")

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
RUNS_DIR = PROJECT_ROOT / "runs"            # Ultralytics writes its training logs here

# Medical-pills: a small detection dataset with one class ('pill') that is NOT
# among the 80 COCO classes, so the detector must learn something new.
DATA_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/medical-pills.zip"
DATASET_DIR = DATA_DIR / "medical-pills"
DATASET_YAML = DATA_DIR / "medical-pills.yaml"
CLASS_NAMES = ["pill"]

BASE_WEIGHTS = MODELS_DIR / "yolo11n.pt"    # YOLO11 nano, pretrained on COCO
WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"
BEST_WEIGHTS = MODELS_DIR / "pill_detector.pt"

SEED = 42
IMAGE_SIZE = 416        # smaller than the default 640 so training is practical on a CPU
EPOCHS = 30
BATCH = 16
CONFIDENCE = 0.25       # boxes below this confidence are not drawn

DEMO_VIDEO = OUTPUTS_DIR / "demo_input.mp4"
