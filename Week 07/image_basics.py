import cv2

from sample_images import BUS, OUTPUT_DIR

# Read the image from disk. OpenCV returns a NumPy array.
image = cv2.imread(str(BUS))

if image is None:
    raise FileNotFoundError(f"Could not read {BUS}")

# Shape is (height, width, channels)
height, width, channels = image.shape

print("Type:", type(image))
print("Shape (height, width, channels):", image.shape)
print("Data type:", image.dtype)
print("Total numbers in the image:", image.size)

# OpenCV stores colours as BGR (blue, green, red), not RGB
blue, green, red = image[100, 200]
print("\nPixel at row 100, column 200 -> B:", blue, "G:", green, "R:", red)

# Cropping is just NumPy slicing: image[rows, columns]
crop = image[200:600, 50:500]
print("Crop shape:", crop.shape)

# Resize to half the width and height
small = cv2.resize(image, (width // 2, height // 2))
print("Resized shape:", small.shape)

# Flip left-right (1), up-down (0) or both (-1)
mirrored = cv2.flip(image, 1)

# Draw on a copy so the original stays unchanged
annotated = image.copy()

cv2.rectangle(annotated, (50, 200), (500, 600), color=(0, 255, 0), thickness=3)
cv2.circle(annotated, (400, 400), radius=40, color=(0, 0, 255), thickness=-1)
cv2.putText(
    annotated, "Hello OpenCV", (60, 180),
    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3
)

# Write the results to disk
cv2.imwrite(str(OUTPUT_DIR / "basics_crop.jpg"), crop)
cv2.imwrite(str(OUTPUT_DIR / "basics_small.jpg"), small)
cv2.imwrite(str(OUTPUT_DIR / "basics_mirrored.jpg"), mirrored)
cv2.imwrite(str(OUTPUT_DIR / "basics_annotated.jpg"), annotated)

print("\nSaved 4 images to:", OUTPUT_DIR)
