import os
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Hugging Face downloads go to the .cache folder on D:, not to the C: drive.
# This must run before 'datasets' is imported.
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT.parents[1] / ".cache" / "huggingface"))
# Plain HTTPS downloads: the newer "Xet" transfer stalled on this network
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

SEED = 42

# SST-2: movie-review sentences labelled positive (1) or negative (0)
SST2_TRAIN_CSV = DATA_DIR / "sst2_train.csv"
SST2_TEST_CSV = DATA_DIR / "sst2_validation.csv"   # official validation split, used as our test set

DEV_FRACTION = 0.05             # 5% of the training sentences for early stopping
MAX_LEN = 50                    # longer sentences are cut to 50 tokens
MIN_FREQ = 2                    # words seen fewer times become <unk>
EMBED_DIM = 100
TEXT_HIDDEN = 128
TEXT_EPOCHS = 4
TEXT_LR = 0.002
TEXT_BATCH = 64

TEXT_RESULTS = OUTPUTS_DIR / "text_results.json"
