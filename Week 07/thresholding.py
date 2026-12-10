import cv2
import numpy as np

from sample_images import BUS, OUTPUT_DIR

gray = cv2.imread(str(BUS), cv2.IMREAD_GRAYSCALE)

# Thresholding turns a grayscale image into black and white:
# pixels above the threshold become 255 (white), the rest 0 (black).

# 1. Fixed threshold chosen by hand
_, fixed = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

# 2. Otsu's method picks the threshold automatically from the histogram
otsu_value, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

# 3. Adaptive threshold: a different threshold for every small region.
#    Useful when lighting changes across the image.
adaptive = cv2.adaptiveThreshold(
    gray, 255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY,
    blockSize=31,
    C=5
)

print("Fixed threshold value: 127")
print("Otsu chose threshold:  ", otsu_value)
print(f"White pixels - fixed:    {(fixed == 255).mean():.1%}")
print(f"White pixels - Otsu:     {(otsu == 255).mean():.1%}")
print(f"White pixels - adaptive: {(adaptive == 255).mean():.1%}")

grid = np.hstack([gray, fixed, otsu, adaptive])
grid = cv2.resize(grid, None, fx=0.3, fy=0.3)

cv2.imwrite(str(OUTPUT_DIR / "threshold_grid.jpg"), grid)
print("\nSaved threshold_grid.jpg  (gray | fixed | Otsu | adaptive)")
