import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO = PROJECT_ROOT.parents[1]                # the AI-ML-INTERNSHIP repository

INDEX_DIR = PROJECT_ROOT / "index"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
EVAL_SET = PROJECT_ROOT / "data" / "eval_set.json"

os.environ.setdefault("HF_HOME", str(REPO / ".cache" / "huggingface"))
# Plain HTTPS downloads: the newer "Xet" transfer stalled on this network
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
sys.stdout.reconfigure(encoding="utf-8")

# The documents the assistant can answer from: the internship plan and the
# READMEs of Weeks 02-06 and their projects.
DOCUMENTS = [
    REPO / "AIS_Applied_AI_ML_Internship_16_Week_Plan.docx",
    REPO / "Week 02" / "README.md",
    REPO / "Week 03" / "README.md",
    REPO / "Week 03" / "bank_churn_project" / "README.md",
    REPO / "Week 04" / "README.md",
    REPO / "Week 04" / "Credit_Card_Customer_Intelligence" / "README.md",
    REPO / "Week 05" / "README.md",
    REPO / "Week 05" / "Telecom_Churn_Prediction" / "README.md",
    REPO / "Week 06" / "README.md",
    REPO / "Week 06" / "CIFAR10_Image_Classification" / "README.md",
]

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
OLLAMA_URL = "http://localhost:11434/api/chat"
LLM_MODEL = "qwen3.5:2b"

CHUNK_WORDS = 120               # words per chunk
CHUNK_OVERLAP = 30              # words repeated between neighbouring chunks
TOP_K = 4                       # chunks given to the LLM per question
MIN_SIMILARITY = 0.30           # below this, the documents probably don't cover the question
MAX_ANSWER_TOKENS = 250
