# Telco EDA — Week 01

Cleaning and exploratory data analysis of the IBM Telco Customer Churn dataset (7,043 customers, 21 columns). The question: **which customers leave, and what do they have in common?**

Dataset: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

## Setup (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run

```powershell
python src/main.py
```

| File | What it does |
|---|---|
| `src/clean.py` | Fixes types and missing values, checks the result, saves `data/cleaned/telco_clean.csv` |
| `src/eda.py` | Draws the figures and writes `outputs/eda_report.md` |
| `src/main.py` | Runs both |
| `notebooks/eda_report.ipynb` | The analysis as a notebook, with its outputs saved. To re-run it, install Jupyter: `python -m pip install notebook` |

## Cleaning

| Problem | Fix |
|---|---|
| `TotalCharges` stored as text because 11 rows are blank | Converted to numbers. All 11 customers have tenure 0 (not billed yet), so the value is 0 |
| `SeniorCitizen` is 0/1 while other columns use Yes/No | Changed to Yes/No |

Checks after cleaning: no missing values, no duplicate customers, only Yes/No in `Churn`, no negative numbers.

## Findings

- **Churn rate:** 26.5%.
- **Outliers:** none by the IQR rule in `tenure`, `MonthlyCharges` or `TotalCharges`.
- **Correlation:** `TotalCharges` is almost exactly tenure × monthly charge (r = 0.9996 with the product). Tenure correlates with churn at -0.35.
- **Strongest links with churn (Cramér's V):** Contract 0.41, OnlineSecurity 0.35, TechSupport 0.34, InternetService 0.32, PaymentMethod 0.30. Gender has almost none (0.009).

| Group | Churn rate |
|---|---:|
| Month-to-month / one-year / two-year contract | 42.7% / 11.3% / 2.8% |
| Fiber optic / DSL / no internet | 41.9% / 19.0% / 7.4% |
| Electronic check | 45.3% |
| Tenure 0–12 / 13–24 / 25–48 / 49–72 months | 47.4% / 28.7% / 20.4% / 9.5% |

![Churn rate by category](outputs/figures/churn_by_category.png)

These are associations, not causes.
