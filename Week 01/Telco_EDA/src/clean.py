"""Step 1: load the raw CSV, fix its problems, check the result, save a clean copy."""
import pandas as pd

import config


def load_raw():
    df = pd.read_csv(config.RAW_CSV)
    print("Raw shape:", df.shape)
    return df


def clean(df):
    df = df.copy()

    # TotalCharges is stored as text because a few rows hold a blank
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    blank = df["TotalCharges"].isna()
    print("Blank TotalCharges:", int(blank.sum()), "- tenure of those rows:", df.loc[blank, "tenure"].unique().tolist())

    # All of them have tenure 0: new customers who have not been billed yet, so the total is 0
    df.loc[blank & (df["tenure"] == 0), "TotalCharges"] = 0.0

    # Same Yes/No style as the other columns
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})

    # Remove accidental spaces around text
    for column in df.select_dtypes(exclude="number").columns:
        df[column] = df[column].str.strip()
    return df


def check(df):
    """Fail loudly if the clean data breaks an assumption."""
    assert df.isna().sum().sum() == 0, "missing values left"
    assert df["customerID"].is_unique, "duplicate customers"
    assert set(df["Churn"]) == {"Yes", "No"}, "unexpected Churn values"
    assert (df[config.NUMERIC] >= 0).all().all(), "negative numbers"

    # TotalCharges should be close to tenure x MonthlyCharges (prices change a little over time)
    expected = df["tenure"] * df["MonthlyCharges"]
    print("Correlation of TotalCharges with tenure x MonthlyCharges:",
          round(df["TotalCharges"].corr(expected), 4))
    print("All checks passed.")


def main():
    config.CLEAN_CSV.parent.mkdir(parents=True, exist_ok=True)
    df = clean(load_raw())
    check(df)
    df.to_csv(config.CLEAN_CSV, index=False)
    print("Clean shape:", df.shape, "->", config.CLEAN_CSV.name)
    return df


if __name__ == "__main__":
    main()
