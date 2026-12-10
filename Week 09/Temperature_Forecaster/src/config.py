import sys
from pathlib import Path

# Print symbols such as ° correctly on Windows consoles
sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

SEED = 42

# Daily minimum temperatures in Melbourne, 1981-1990 (3,650 days)
TEMPS_URL = (
    "https://raw.githubusercontent.com/jbrownlee/Datasets/master/"
    "daily-min-temperatures.csv"
)
TEMPS_CSV = DATA_DIR / "daily-min-temperatures.csv"

TRAIN_END = "1988-12-31"        # 1981-1988: train
VAL_END = "1989-12-31"          # 1989: validation (early stopping)
                                # 1990: test (final results only)
WINDOW = 30                     # use the last 30 days to predict the next day
FORECAST_HIDDEN = 64
FORECAST_EPOCHS = 40
FORECAST_LR = 0.001
FORECAST_BATCH = 64

FORECAST_RESULTS = OUTPUTS_DIR / "forecast_results.json"
