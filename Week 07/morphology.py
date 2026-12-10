import cv2
import numpy as np

from sample_images import OUTPUT_DIR

# A white square with problems: black holes inside it and white specks around it
rng = np.random.default_rng(0)

image = np.zeros((300, 300), dtype=np.uint8)
image[75:225, 75:225] = 255

# Small black holes inside the square
for _ in range(40):
    r, c = rng.integers(80, 220, size=2)
    image[r:r + 3, c:c + 3] = 0

# Small white specks of noise outside
for _ in range(60):
    r, c = rng.integers(0, 297, size=2)
    if not (70 < r < 230 and 70 < c < 230):
        image[r:r + 2, c:c + 2] = 255

# The structuring element: the small shape that slides over the image
kernel = np.ones((5, 5), dtype=np.uint8)

# Erosion: a pixel stays white only if ALL pixels under the kernel are white.
# White areas shrink and small specks disappear.
eroded = cv2.erode(image, kernel)

# Dilation: a pixel becomes white if ANY pixel under the kernel is white.
# White areas grow and small holes fill in.
dilated = cv2.dilate(image, kernel)

# Opening = erosion then dilation: removes small white specks, keeps big shapes
opened = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)

# Closing = dilation then erosion: fills small black holes, keeps big shapes
closed = cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)

# Both: open to clean the outside, then close to fill the inside
cleaned = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)


def count_regions(img):
    # Number of separate white blobs (minus 1 for the background)
    count, _ = cv2.connectedComponents(img)
    return count - 1


for name, img in [
    ("original", image), ("eroded", eroded), ("dilated", dilated),
    ("opened", opened), ("closed", closed), ("open+close", cleaned)
]:
    print(f"{name:<11} white blobs: {count_regions(img):3d}   white pixels: {(img == 255).sum():6d}")

grid = np.vstack([
    np.hstack([image, eroded, dilated]),
    np.hstack([opened, closed, cleaned])
])
cv2.imwrite(str(OUTPUT_DIR / "morphology_grid.jpg"), grid)
print("\nSaved morphology_grid.jpg")
print("Top: original | eroded | dilated    Bottom: opened | closed | open+close")
