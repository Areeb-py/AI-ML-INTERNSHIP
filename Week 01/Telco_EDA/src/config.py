from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
CLEAN_CSV = PROJECT_ROOT / "data" / "cleaned" / "telco_clean.csv"
OUTPUTS = PROJECT_ROOT / "outputs"
FIGURES = OUTPUTS / "figures"

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
