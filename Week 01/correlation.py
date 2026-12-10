import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
n = 500

hours = rng.uniform(0, 10, n)
df = pd.DataFrame({
    "hours_studied": hours,
    "score": 40 + 5 * hours + rng.normal(0, 8, n),          # rises with hours
    "free_time": 12 - hours + rng.normal(0, 1, n),          # falls with hours
    "shoe_size": rng.normal(42, 2, n),                      # unrelated
    "u_shape": (hours - 5) ** 2 + rng.normal(0, 1, n),      # related, but not in a straight line
    "cubed": hours ** 3,                                    # always rises, but curved
})

print("Pearson correlation with hours_studied (straight-line relationships):")
print(df.corr()["hours_studied"].round(2).to_string())

print("\nSpearman correlation (uses ranks: any relationship that always rises or falls):")
print(df.corr(method="spearman")["hours_studied"].round(2).to_string())

print("\nu_shape clearly depends on hours, yet its correlation is near 0: always plot the data.")

# Correlation is not causation: a hidden cause can link two unrelated things
temperature = rng.uniform(10, 40, n)
ice_cream = 20 * temperature + rng.normal(0, 60, n)
drownings = 0.3 * temperature + rng.normal(0, 1, n)
print(f"\nice cream sales vs drownings: {np.corrcoef(ice_cream, drownings)[0, 1]:.2f}")
residual_a = ice_cream - np.polyval(np.polyfit(temperature, ice_cream, 1), temperature)
residual_b = drownings - np.polyval(np.polyfit(temperature, drownings, 1), temperature)
print(f"after removing the effect of temperature: {np.corrcoef(residual_a, residual_b)[0, 1]:.2f}")
