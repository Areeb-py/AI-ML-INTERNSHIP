from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

OUTPUT = Path(__file__).resolve().parent / "outputs"
OUTPUT.mkdir(exist_ok=True)
rng = np.random.default_rng(1)

df = pd.DataFrame({
    "group": rng.choice(["A", "B", "C"], 300),
    "height": rng.normal(170, 8, 300),
})
df["weight"] = 0.9 * df["height"] - 85 + rng.normal(0, 6, 300) + df["group"].map({"A": 0, "B": 4, "C": 8})

# Matplotlib: full control, you draw each part yourself
figure, axes = plt.subplots(1, 3, figsize=(13, 3.8))
axes[0].plot(np.arange(1, 13), rng.integers(20, 60, 12), marker="o")
axes[0].set(title="Line: change over time", xlabel="Month", ylabel="Sales")
counts = df["group"].value_counts().sort_index()
axes[1].bar(counts.index, counts.values)
axes[1].set(title="Bar: compare categories", ylabel="Count")
axes[2].scatter(df["height"], df["weight"], s=10)
axes[2].set(title="Scatter: two numbers", xlabel="Height", ylabel="Weight")
plt.tight_layout()
plt.savefig(OUTPUT / "matplotlib_basics.png", dpi=120)
plt.close(figure)

# Seaborn: built on Matplotlib, statistical charts straight from a DataFrame
figure, axes = plt.subplots(1, 3, figsize=(13, 3.8))
sns.histplot(data=df, x="weight", hue="group", kde=True, ax=axes[0])
sns.boxplot(data=df, x="group", y="weight", order=["A", "B", "C"], ax=axes[1])
sns.heatmap(df[["height", "weight"]].corr(), annot=True, vmin=-1, vmax=1, cmap="coolwarm", ax=axes[2])
for axis, title in zip(axes, ["Histogram by group", "Box plot by group", "Correlation heatmap"]):
    axis.set_title(title)
plt.tight_layout()
plt.savefig(OUTPUT / "seaborn_basics.png", dpi=120)
plt.close(figure)

print("Mean weight per group:", df.groupby("group")["weight"].mean().round(1).to_dict())
print("Saved outputs/matplotlib_basics.png and outputs/seaborn_basics.png")
