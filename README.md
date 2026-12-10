# AI-ML-INTERNSHIP

Work and learning log for the 16-week AIS Applied AI/ML Internship. The weeks go from data handling and classic machine learning through deep learning, computer vision, NLP and speech to large language models, RAG and agents.

## How Each Week Is Organised

Every week follows the same pattern:

1. **Practice files** – short, heavily commented scripts, one per concept, run from the week folder.
2. **Practical project** – a complete project in its own folder (`src/`, `data/`, `models/`, `outputs/`) with its own README, setup and run order.
3. **Weekly README** – topics covered, practice files, project workflow, results, tools and key learning outcomes.

All results in the READMEs were measured on a CPU-only laptop.

## Weekly Overview

| Week | Topic | Practical Project | Highlight |
|---|---|---|---|
| [01](Week%2001/) | Tooling, Data Handling and EDA | Telco EDA | Contract type has the strongest link with churn (42.7% month-to-month vs 2.8% two-year). |
| [02](Week%2002/) | Supervised Machine Learning | Classification and regression practice | Train-test splits, cross-validation and evaluation metrics. |
| [03](Week%2003/) | Tree-Based Models & Feature Engineering | Bank Customer Churn Prediction | LightGBM: 86.75% accuracy, XGBoost: 86.59% ROC-AUC. |
| [04](Week%2004/) | Unsupervised Machine Learning | Credit Card Customer Intelligence | Customer segments with K-Means, GMM and DBSCAN; anomalies with Isolation Forest. |
| [05](Week%2005/) | Neural Networks and PyTorch | Telecom Customer Churn Prediction | NumPy network vs PyTorch network (PyTorch ROC-AUC 0.833). |
| [06](Week%2006/) | CNNs and Image Classification | CIFAR-10 Image Classification | Pretrained ResNet-18: 84.1% vs 75.3% for a CNN from scratch. |
| [07](Week%2007/) | OpenCV: Images and Video | Object Tracker | Keeps following objects past a decoy and behind an obstacle. |
| [08](Week%2008/) | Object Detection with YOLO | Pill Detector | mAP@0.5 of 0.993, real time on the demo video. |
| [09](Week%2009/) | RNN, LSTM and GRU for Time Series | Temperature Forecaster | GRU: 1.705 °C mean error, better than all baselines. |
| [10](Week%2010/) | Recurrent Networks for Text | Sentiment RNN | Bidirectional GRU: 85.8% on SST-2. |
| [11](Week%2011/) | NLP and Transformers | Transformer Sentiment Classifier | Fine-tuned DistilBERT: 87.5% with 8,000 sentences. |
| [12](Week%2012/) | Speech AI: STT and TTS | Voice Pipeline | English and Urdu speech → text → reply → speech. |
| [13](Week%2013/) | LLMs and Prompt Engineering | Prompt Tester | Labels + examples: 94% vs 6% for a vague prompt. |
| [14](Week%2014/) | Embeddings and RAG | Internship Q&A Assistant | Retrieval raised correct answers from 20% to 73%. |
| [15](Week%2015/) | LangChain | Document Helper | Chains, structured output, tools and RAG with LangChain. |
| [16](Week%2016/) | LangGraph and Agents | Course Agent | Agent with tools, memory, human approval and hybrid search. |

## Repository Structure

```text
AI-ML-INTERNSHIP/
├── Week 01/ … Week 16/
│   ├── README.md              # Weekly summary
│   ├── *.py                   # Practice files
│   └── <Project>/             # Practical project with its own README
├── AIS_Applied_AI_ML_Internship_16_Week_Plan.docx
├── .gitignore
└── README.md
```

## Setup

- Python 3.14, CPU only.
- Each project lists its packages in its own `requirements.txt`:

```powershell
python -m pip install -r requirements.txt
```

- Weeks 13–16 use a local language model through [Ollama](https://ollama.com). Install Ollama, start it, and download the model once:

```powershell
ollama pull qwen3.5:2b
```

- Datasets and pretrained models are downloaded by each project's scripts on first run and are not committed.

## Tools & Libraries

- Python, NumPy, Pandas
- Matplotlib, Seaborn
- Scikit-learn, XGBoost, LightGBM
- PyTorch, Torchvision
- OpenCV, Ultralytics YOLO
- Hugging Face Transformers, Sentence-Transformers, FAISS
- Whisper, wav2vec2, MMS-TTS
- Ollama, LangChain, LangGraph
- Git and GitHub
