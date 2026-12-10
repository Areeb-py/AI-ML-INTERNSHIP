import time

import numpy as np

# Arrays: grids of numbers that all have the same type
a = np.array([1, 2, 3, 4])
m = np.array([[1, 2, 3], [4, 5, 6]])
print("a:", a, "shape:", a.shape, "dtype:", a.dtype)
print("m shape (rows, columns):", m.shape)

# Arithmetic works on every element at once (vectorisation)
print("\na * 10:", a * 10)
print("a > 2: ", a > 2)
print("a[a > 2]:", a[a > 2], "(boolean mask: keep only the True positions)")

# Aggregation along an axis: 0 = down the columns, 1 = across the rows
print("\nSum of all:", m.sum(), " per column:", m.sum(axis=0), " per row:", m.sum(axis=1))

# Slicing and reshaping
print("First row:", m[0], " last column:", m[:, -1])
print("Reshaped to (3, 2):\n", m.reshape(3, 2))

# Broadcasting: a small array is stretched to fit a bigger one
print("m - column means:\n", m - m.mean(axis=0))

# Missing numbers are nan, and normal functions return nan when they meet one
values = np.array([10.0, np.nan, 30.0])
print("\nmean:", values.mean(), " nanmean:", np.nanmean(values))

# Why NumPy: the same calculation in a Python loop and vectorised
numbers = np.random.default_rng(0).normal(size=1_000_000)
start = time.perf_counter()
total = 0.0
for value in numbers:
    total += value * value
loop = time.perf_counter() - start
start = time.perf_counter()
fast_total = (numbers * numbers).sum()
fast = time.perf_counter() - start
print(f"\nSum of squares of 1,000,000 numbers: loop {loop * 1000:.0f} ms, NumPy {fast * 1000:.1f} ms")
print("Same answer:", np.isclose(total, fast_total))
