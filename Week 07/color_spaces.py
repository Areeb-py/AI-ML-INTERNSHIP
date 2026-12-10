import cv2
import numpy as np

from sample_images import BUS, OUTPUT_DIR

image = cv2.imread(str(BUS))

# Grayscale: one channel, brightness only
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# RGB: same colours, channel order reversed (what matplotlib expects)
rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# HSV: Hue (colour, 0-179 in OpenCV), Saturation (how strong), Value (how bright)
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

print("BGR shape: ", image.shape)
print("Gray shape:", gray.shape)
print("HSV shape: ", hsv.shape)

# The same pixel in three colour spaces
row, col = 300, 300
print("\nPixel BGR:", image[row, col])
print("Pixel RGB:", rgb[row, col])
print("Pixel HSV:", hsv[row, col])

# Colour masking: keep only blue-ish pixels.
# In HSV a colour is one hue range, which is much easier than in BGR.
lower_blue = np.array([100, 80, 50])
upper_blue = np.array([130, 255, 255])

mask = cv2.inRange(hsv, lower_blue, upper_blue)

# Keep the original pixels only where the mask is white
blue_only = cv2.bitwise_and(image, image, mask=mask)

share = (mask > 0).mean()
print(f"\nShare of pixels detected as blue: {share:.1%}")

cv2.imwrite(str(OUTPUT_DIR / "colour_gray.jpg"), gray)
cv2.imwrite(str(OUTPUT_DIR / "colour_blue_mask.jpg"), mask)
cv2.imwrite(str(OUTPUT_DIR / "colour_blue_only.jpg"), blue_only)

print("Saved grayscale, mask and masked images to:", OUTPUT_DIR)
