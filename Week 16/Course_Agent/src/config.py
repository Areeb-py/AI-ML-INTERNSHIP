import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO = PROJECT_ROOT.parents[1]
WEEK14 = REPO / "Week 14" / "Internship_QA_Assistant"

OUTPUTS = PROJECT_ROOT / "outputs"
NOTES = PROJECT_ROOT / "notes"
NEW_QUESTIONS = PROJECT_ROOT / "data" / "new_questions.json"
OLD_QUESTIONS = WEEK14 / "data" / "eval_set.json"

# Local only: no tracing to LangSmith, no downloads
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ.setdefault("HF_HOME", str(REPO / ".cache" / "huggingface"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.stdout.reconfigure(encoding="utf-8")

# The same 10 documents, models and number of passages as Week 14
DOCUMENTS = [
    REPO / "AIS_Applied_AI_ML_Internship_16_Week_Plan.docx",
    *[REPO / f"Week {n:02d}" / "README.md" for n in range(2, 7)],
    REPO / "Week 03" / "bank_churn_project" / "README.md",
    REPO / "Week 04" / "Credit_Card_Customer_Intelligence" / "README.md",
    REPO / "Week 05" / "Telecom_Churn_Prediction" / "README.md",
    REPO / "Week 06" / "CIFAR10_Image_Classification" / "README.md",
]
LLM_MODEL = "qwen3.5:2b"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 4
MIN_SIMILARITY = 0.30
MAX_REWRITES = 1
MAX_GENERATIONS = 2
