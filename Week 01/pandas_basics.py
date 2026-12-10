import pandas as pd

df = pd.DataFrame({
    "name": ["Ali", "Sara", "Omar", "Hina", "Bilal", "Zara"],
    "city": ["Lahore", "Karachi", "Lahore", "Islamabad", "Karachi", "Lahore"],
    "age": [23, 31, 27, 45, 38, 29],
    "salary": [50000, 82000, 61000, 120000, 95000, 58000],
})

print(df.head(3))
print("\nShape:", df.shape)
print("Types:\n" + df.dtypes.to_string())

# Selecting: a column, some columns, rows by condition
print("\nOver 30 and earning more than 90,000:")
print(df.loc[(df["age"] > 30) & (df["salary"] > 90000), ["name", "age", "salary"]])

# New columns
df["salary_k"] = df["salary"] / 1000
df["senior"] = df["age"] >= 35

# Sorting
print("\nTop 3 salaries:")
print(df.sort_values("salary", ascending=False)[["name", "salary"]].head(3).to_string(index=False))

# Group by: split into groups, summarise each group
print("\nPer city:")
print(df.groupby("city").agg(people=("name", "count"), mean_salary=("salary", "mean")).round(0))

# Joining two tables on a shared column (like SQL)
provinces = pd.DataFrame({"city": ["Lahore", "Karachi"], "province": ["Punjab", "Sindh"]})
merged = df.merge(provinces, on="city", how="left")
print("\nLeft join (Islamabad has no match, so it becomes missing):")
print(merged[["name", "city", "province"]].to_string(index=False))

print("\nStatistics of the number columns:")
print(df[["age", "salary"]].describe().round(1))
