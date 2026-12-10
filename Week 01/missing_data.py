import numpy as np
import pandas as pd

df = pd.DataFrame({
    "age": [25, np.nan, 47, 35, np.nan, 52],
    "income": ["42000", "58000", " ", "61000", "n/a", "75000"],   # numbers stored as text
    "city": ["Lahore", "Karachi", None, "Lahore", "Lahore", "Karachi"],
})

# Step 1: find the missing values. Blanks and 'n/a' in a text column are NOT counted yet!
print("Missing before converting types:\n" + df.isna().sum().to_string())

# Step 2: convert text to numbers; anything unreadable becomes missing
df["income"] = pd.to_numeric(df["income"], errors="coerce")
print("\nMissing after converting income to numbers:\n" + df.isna().sum().to_string())

# Step 3: choose a strategy
print("\nA) Drop rows with any missing value:", len(df.dropna()), "of", len(df), "rows left")

filled = df.copy()
filled["age"] = filled["age"].fillna(filled["age"].median())         # median: not fooled by outliers
filled["income"] = filled["income"].fillna(filled["income"].median())
filled["city"] = filled["city"].fillna(filled["city"].mode()[0])     # most common category
print("\nB) Fill with the median (numbers) or most common value (text):")
print(filled)

flagged = df.copy()
flagged["age_was_missing"] = flagged["age"].isna()
print("\nC) Keep a flag, because 'missing' can be information in itself:")
print(flagged[["age", "age_was_missing"]])

print("\nAsk WHY a value is missing before choosing. In the project, TotalCharges is blank")
print("only for brand-new customers, so the right value is 0, not the median.")
