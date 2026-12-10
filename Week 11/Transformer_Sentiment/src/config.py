import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO = PROJECT_ROOT.parents[1]

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Store Hugging Face downloads on D:, shared by all weeks.
os.environ.setdefault("HF_HOME", str(REPO / ".cache" / "huggingface"))
# Plain HTTPS downloads: the newer "Xet" transfer stalled on this network
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

MODEL_NAME = "distilbert/distilbert-base-uncased"
SEED = 42

# Same data as Week 10, so the comparison is fair
SST2_TRAIN_CSV = DATA_DIR / "sst2_train.csv"
SST2_TEST_CSV = DATA_DIR / "sst2_validation.csv"

# Fine-tuning a 66-million-parameter model on a CPU is slow, so we use a
# random subset of the training sentences. Week 10's LSTM used all 64,000.
TRAIN_SUBSET = 8000
DEV_SIZE = 1000
MAX_LEN = 64
BATCH_SIZE = 32
EPOCHS = 2
LEARNING_RATE = 2e-5            # small: we only want to adjust the pretrained weights
WARMUP_FRACTION = 0.1
WEIGHT_DECAY = 0.01

FINETUNED_DIR = MODELS_DIR / "distilbert-sst2"
RESULTS_JSON = OUTPUTS_DIR / "results.json"

# Week 10's trained BiLSTM, loaded for the head-to-head comparison
WEEK10_PROJECT = REPO / "Week 10" / "Sentiment_RNN"
WEEK10_LSTM = WEEK10_PROJECT / "models" / "text_lstm.pth"
WEEK10_RESULTS = WEEK10_PROJECT / "outputs" / "text_results.json"
