# Week 01 – Tooling, Data Handling and EDA

## Overview

This week covers the tools every later week relies on: Git, virtual environments and project structure, NumPy and Pandas for handling data, and Matplotlib and Seaborn for looking at it.

The ideas are practised in small scripts and then applied in an exploratory data analysis (EDA) of a real customer dataset.

## Topics Covered

- Git and GitHub workflow: staging, commits, branches, merging, `.gitignore`.
- Virtual environments and project structure.
- NumPy arrays, vectorisation and broadcasting.
- Pandas: selecting, grouping, joining and summarising tables.
- Missing data: finding it and choosing a strategy.
- Distributions, skewness and outliers (IQR and z-score).
- Correlation (Pearson and Spearman) and why it is not causation.
- Charts with Matplotlib and Seaborn.

## Practice Files

| File | What it covers |
|---|---|
| `git_workflow.py` | Commits, a branch, a merge and `.gitignore`, run in a temporary repository. |
| `virtual_environments.py` | Creates a virtual environment and shows that it starts empty. |
| `numpy_basics.py` | Arrays, masks, axes, broadcasting, and a loop vs vectorised speed test. |
| `pandas_basics.py` | Filtering, new columns, group by and joins on a small table. |
| `missing_data.py` | Hidden missing values in text columns and three ways to handle them. |
| `distributions_outliers.py` | Normal vs skewed data, the log transform, IQR and z-score outliers. |
| `correlation.py` | Pearson vs Spearman, a relationship correlation misses, and a hidden cause. |
| `matplotlib_seaborn.py` | Line, bar, scatter, histogram, box plot and heatmap. |

Charts are saved in `outputs/`.

## Practical Project – Telco EDA

Cleaned the IBM Telco Customer Churn dataset and explored which customers leave. See `Telco_EDA/README.md` for setup and run order.

### Project Workflow

1. Loading and inspecting the raw CSV.
2. Cleaning: types, missing values, consistent categories.
3. Automatic checks on the cleaned data.
4. Distributions and outliers.
5. Correlation between numeric columns, and the strength of the link between categories and churn.
6. An EDA report and an EDA notebook.

### Main Findings

- 26.5% of 7,043 customers left.
- Contract type has the strongest link with churn: 42.7% of month-to-month customers left, 2.8% on two-year contracts.
- 47.4% of customers in their first year left, and 9.5% of those who stayed more than four years.
- The 11 blank `TotalCharges` values all belong to customers with tenure 0, so the correct value is 0.

## Tools & Libraries

- Git
- Python
- NumPy
- Pandas
- SciPy
- Matplotlib
- Seaborn

## Key Learning Outcomes

- Practised the everyday Git workflow with branches and merges.
- Understood why each project gets its own virtual environment.
- Learned to think in whole arrays and tables instead of loops.
- Learned to ask why a value is missing before filling it.
- Distinguished a long tail from real errors when looking for outliers.
- Understood what correlation measures and what it misses.

## Weekly Summary

Practised the basic data tools and used them to clean and explore a real dataset. The analysis shows that contract type and time as a customer are most strongly linked to churn.
