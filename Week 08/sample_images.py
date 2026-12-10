"""Shared helper: find the sample photos that come with Ultralytics.

The practice scripts use two photos (bus.jpg and zidane.jpg) that are installed
together with the ultralytics package, so nothing has to be downloaded.
"""
import os
import urllib.request
from pathlib import Path

# Offline mode: Ultralytics sends no usage statistics and downloads nothing by itself
os.environ.setdefault("YOLO_OFFLINE", "1")

import ultralytics  # noqa: E402

ASSETS = Path(ultralytics.__file__).parent / "assets"
WEEK_DIR = Path(__file__).resolve().parent

# YOLO11 nano weights, pretrained on COCO (about 5 MB, downloaded once)
WEIGHTS = WEEK_DIR / "yolo11n.pt"
WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"


def ensure_weights():
    if not WEIGHTS.exists():
        print("Downloading", WEIGHTS_URL)
        urllib.request.urlretrieve(WEIGHTS_URL, WEIGHTS)
    return WEIGHTS

BUS = ASSETS / "bus.jpg"
ZIDANE = ASSETS / "zidane.jpg"

# Every practice script saves its pictures here
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
