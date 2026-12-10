"""Step 2: explore the clean data and write figures and a report."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

import config


def iqr_outliers(series):
    q1, q3 = series.quantile([0.25, 0.75])
    spread = q3 - q1
    return int(((series < q1 - 1.5 * spread) | (series > q3 + 1.5 * spread)).sum())


def cramers_v(a, b):
    """Strength of the link between two categorical columns: 0 = none, 1 = perfect."""
    table = pd.crosstab(a, b)
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    return np.sqrt(chi2 / (table.to_numpy().sum() * (min(table.shape) - 1)))


def save(name):
    plt.tight_layout()
    plt.savefig(config.FIGURES / name, dpi=120)
    plt.close()


def make_figures(df, numeric_corr):
    figure, axes = plt.subplots(1, 3, figsize=(14, 4))
    for axis, column in zip(axes, config.NUMERIC):
        sns.histplot(data=df, x=column, hue="Churn", bins=30, ax=axis)
    save("distributions.png")

    figure, axes = plt.subplots(1, 3, figsize=(14, 4))
    for axis, column in zip(axes, config.NUMERIC):
        sns.boxplot(data=df, x="Churn", y=column, order=["No", "Yes"], ax=axis)
    save("boxplots.png")

    figure, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for axis, column in zip(axes, ["Contract", "InternetService", "PaymentMethod"]):
        rates = df["Churn"].eq("Yes").groupby(df[column]).mean().sort_values()
        axis.barh(rates.index, rates.values * 100)
        axis.set(title=f"Churn rate by {column}", xlabel="Percent")
    save("churn_by_category.png")

    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(numeric_corr, annot=True, fmt=".2f", vmin=-1, vmax=1, cmap="coolwarm")
    save("correlation.png")


def main():
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(config.CLEAN_CSV)
    churned = df["Churn"].eq("Yes")
    numeric_corr = df[config.NUMERIC].assign(Churn=churned.astype(int)).corr()
    make_figures(df, numeric_corr)

    numeric = pd.DataFrame({
        "mean": df[config.NUMERIC].mean(), "median": df[config.NUMERIC].median(),
        "std": df[config.NUMERIC].std(), "skewness": df[config.NUMERIC].skew(),
        "IQR outliers": [iqr_outliers(df[c]) for c in config.NUMERIC],
    }).round(2)

    categories = [c for c in df.columns if c not in config.NUMERIC + ["customerID", "Churn"]]
    strength = pd.Series({c: cramers_v(df[c], df["Churn"]) for c in categories}).sort_values(ascending=False)

    lines = ["# EDA report: Telco customer churn", "",
             f"{len(df):,} customers, {df.shape[1]} columns. Overall churn rate: **{churned.mean():.1%}**.", "",
             "## Numeric columns", "", "| Column | Mean | Median | Std | Skewness | IQR outliers |", "|---|---:|---:|---:|---:|---:|"]
    for name, row in numeric.iterrows():
        lines.append(f"| {name} | {row['mean']:,.2f} | {row['median']:,.2f} | {row['std']:,.2f} | {row['skewness']:.2f} | {int(row['IQR outliers'])} |")
    lines += ["", "## Correlation", "", "| Pair | Pearson r |", "|---|---:|"]
    for a, b in [("tenure", "TotalCharges"), ("MonthlyCharges", "TotalCharges"), ("tenure", "MonthlyCharges"),
                 ("tenure", "Churn"), ("MonthlyCharges", "Churn"), ("TotalCharges", "Churn")]:
        lines.append(f"| {a} - {b} | {numeric_corr.loc[a, b]:.2f} |")
    lines += ["", "## Strength of the link with churn (Cramer's V)", "", "| Column | Cramer's V |", "|---|---:|"]
    lines += [f"| {c} | {v:.3f} |" for c, v in strength.items()]
    lines += ["", "## Churn rate by group", "", "| Group | Customers | Churn rate |", "|---|---:|---:|"]
    for column in ["Contract", "InternetService", "PaymentMethod", "OnlineSecurity", "SeniorCitizen", "gender"]:
        for value, group in df.groupby(column):
            lines.append(f"| {column} = {value} | {len(group):,} | {group['Churn'].eq('Yes').mean():.1%} |")
    bands = pd.cut(df["tenure"], [-1, 12, 24, 48, 72], labels=["0-12", "13-24", "25-48", "49-72"])
    for value, group in df.groupby(bands, observed=True):
        lines.append(f"| tenure {value} months | {len(group):,} | {group['Churn'].eq('Yes').mean():.1%} |")
    report = "\n".join(lines) + "\n"
    (config.OUTPUTS / "eda_report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
