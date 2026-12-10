"""Shared helper: find the sample photos that come with Ultralytics.

The practice scripts use two photos (bus.jpg and zidane.jpg) that are installed
together with the ultralytics package, so nothing has to be downloaded.
"""
import os
from pathlib import Path

# Offline mode: Ultralytics sends no usage statistics and downloads nothing by itself
os.environ.setdefault("YOLO_OFFLINE", "1")

import ultralytics  # noqa: E402

ASSETS = Path(ultralytics.__file__).parent / "assets"

BUS = ASSETS / "bus.jpg"
ZIDANE = ASSETS / "zidane.jpg"

# Every practice script saves its pictures here
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
