"""Import this first in every Week 11 script.

It makes Hugging Face store downloaded models on D: in the repository's .cache folder
instead of the nearly full C: drive. It must run before 'transformers' is imported.
"""
import os
from pathlib import Path

CACHE = Path(__file__).resolve().parents[1] / ".cache" / "huggingface"
os.environ.setdefault("HF_HOME", str(CACHE))
# Plain HTTPS downloads: the newer "Xet" transfer stalled on this network
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

MODEL_NAME = "distilbert/distilbert-base-uncased"
