from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

OUTPUT = Path(__file__).resolve().parent / "outputs"
OUTPUT.mkdir(exist_ok=True)
rng = np.random.default_rng(42)

normal = rng.normal(50, 10, 1000)               # symmetric bell shape
skewed = rng.lognormal(3, 0.8, 1000)            # long tail to the right, like incomes

for name, data in [("normal", normal), ("skewed", skewed)]:
    print(f"{name:<7} mean {data.mean():6.1f}  median {np.median(data):6.1f}  "
          f"std {data.std():5.1f}  skewness {stats.skew(data):5.2f}")
print("In a skewed distribution the long tail pulls the mean away from the median.")

# A log transform often makes right-skewed data close to normal
print(f"skewness after log: {stats.skew(np.log(skewed)):.2f}")


def iqr_outliers(data):
    q1, q3 = np.percentile(data, [25, 75])
    spread = q3 - q1
    return (data < q1 - 1.5 * spread) | (data > q3 + 1.5 * spread)


def z_outliers(data):
    return np.abs((data - data.mean()) / data.std()) > 3


# Plant three obvious outliers and see which method finds them
with_outliers = np.append(normal, [150, 160, -60])
print("\nNormal data + 3 planted outliers:")
print("  IQR rule flags:    ", iqr_outliers(with_outliers).sum(), "values, including the planted 3:",
      iqr_outliers(with_outliers)[-3:].all())
print("  z-score rule flags:", z_outliers(with_outliers).sum(), "values, including the planted 3:",
      z_outliers(with_outliers)[-3:].all())
print("Skewed data, nothing planted: IQR flags", iqr_outliers(skewed).sum(),
      "- a long tail is not the same as errors")

figure, axes = plt.subplots(1, 3, figsize=(13, 3.8))
axes[0].hist(normal, bins=30); axes[0].set_title("Normal")
axes[1].hist(skewed, bins=30); axes[1].set_title("Right-skewed")
axes[2].boxplot(with_outliers); axes[2].set_title("Box plot with outliers")
plt.tight_layout()
plt.savefig(OUTPUT / "distributions.png", dpi=120)
print("\nSaved outputs/distributions.png")
