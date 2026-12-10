import cv2
import numpy as np

from sample_images import BUS, OUTPUT_DIR

image = cv2.imread(str(BUS))

# Add random noise so the effect of each filter is easy to see
rng = np.random.default_rng(42)
noise = rng.normal(0, 25, image.shape)
noisy = np.clip(image + noise, 0, 255).astype(np.uint8)

# 1. Average blur: every pixel becomes the mean of its 5x5 neighbourhood
average = cv2.blur(noisy, (5, 5))

# 2. Gaussian blur: a weighted mean, nearby pixels count more
gaussian = cv2.GaussianBlur(noisy, (5, 5), sigmaX=0)

# 3. Median blur: the median of the neighbourhood, great for salt-and-pepper noise
median = cv2.medianBlur(noisy, 5)

# 4. A custom kernel with filter2D: sharpening.
#    This is exactly the convolution from Week 06, applied to a photo.
sharpen_kernel = np.array([
    [0, -1, 0],
    [-1, 5, -1],
    [0, -1, 0]
])
sharpened = cv2.filter2D(image, ddepth=-1, kernel=sharpen_kernel)


def noise_level(img):
    # Difference between the image and a smoothed copy: a rough noise estimate
    smooth = cv2.GaussianBlur(img, (9, 9), 0)
    return np.abs(img.astype(float) - smooth.astype(float)).mean()


print(f"Noise level, original: {noise_level(image):.2f}")
print(f"Noise level, noisy:    {noise_level(noisy):.2f}")
print(f"Noise level, average:  {noise_level(average):.2f}")
print(f"Noise level, gaussian: {noise_level(gaussian):.2f}")
print(f"Noise level, median:   {noise_level(median):.2f}")

# Put the versions side by side in one picture (top row and bottom row)
top = np.hstack([noisy, average, gaussian])
bottom = np.hstack([median, sharpened, image])
grid = np.vstack([top, bottom])
grid = cv2.resize(grid, None, fx=0.35, fy=0.35)

cv2.imwrite(str(OUTPUT_DIR / "filtering_grid.jpg"), grid)
print("\nSaved filtering_grid.jpg")
print("Top: noisy | average | gaussian    Bottom: median | sharpened | original")
