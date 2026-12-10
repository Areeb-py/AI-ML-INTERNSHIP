import cv2
import numpy as np

from sample_images import OUTPUT_DIR

# Build a simple test image with known shapes, so the result is easy to check
canvas = np.zeros((400, 600, 3), dtype=np.uint8)

cv2.rectangle(canvas, (40, 60), (200, 220), (255, 255, 255), -1)
cv2.circle(canvas, (350, 140), 80, (255, 255, 255), -1)
triangle = np.array([[470, 300], [560, 300], [515, 200]])
cv2.fillPoly(canvas, [triangle], (255, 255, 255))
cv2.rectangle(canvas, (60, 280), (90, 310), (255, 255, 255), -1)  # small square

gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)

# Canny edge detection: finds places where brightness changes sharply.
# Gradients below 50 are ignored, above 150 are definite edges.
edges = cv2.Canny(gray, threshold1=50, threshold2=150)

# Contours: the outlines of white regions
contours, _ = cv2.findContours(gray, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

print("Number of shapes found:", len(contours))

result = canvas.copy()

for index, contour in enumerate(contours):

    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, closed=True)

    # Simplify the outline to count its corners
    corners = cv2.approxPolyDP(contour, 0.03 * perimeter, closed=True)

    if len(corners) == 3:
        name = "triangle"
    elif len(corners) == 4:
        name = "rectangle"
    else:
        name = "circle"

    # Bounding box: the smallest upright rectangle around the shape.
    # This (x, y, width, height) box is exactly what object detectors predict.
    x, y, w, h = cv2.boundingRect(contour)

    cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.putText(result, name, (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    print(f"Shape {index}: {name:<9} area={area:7.0f}  box=(x={x}, y={y}, w={w}, h={h})")

edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
cv2.imwrite(str(OUTPUT_DIR / "edges_and_contours.jpg"), np.hstack([edges_bgr, result]))
print("\nSaved edges_and_contours.jpg  (edges | boxes)")
