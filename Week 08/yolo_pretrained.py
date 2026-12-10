"""Run a YOLO model pretrained on COCO (80 everyday object classes) on a photo."""
import cv2

from sample_images import BUS, OUTPUT_DIR, ensure_weights
from ultralytics import YOLO

# The weights file (about 5 MB) is downloaded into this folder the first time
model = YOLO(str(ensure_weights()))

print("Model classes:", len(model.names), "-> first few:", list(model.names.values())[:8])

# conf: ignore boxes below 25% confidence; iou: the NMS overlap threshold
results = model.predict(source=str(BUS), conf=0.25, iou=0.7, verbose=False)

result = results[0]     # one result per input image
boxes = result.boxes

print(f"\nDetected {len(boxes)} objects in {BUS.name}:")

for box in boxes:
    class_id = int(box.cls)
    name = model.names[class_id]
    confidence = float(box.conf)
    x1, y1, x2, y2 = box.xyxy[0].tolist()
    print(f"  {name:<10} {confidence:.2f}  box=({x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f})")

# Speed of each stage in milliseconds
print("\nTime per stage (ms):", {k: round(v, 1) for k, v in result.speed.items()})

# result.plot() draws the boxes and labels and returns a BGR image for OpenCV
annotated = result.plot()
cv2.imwrite(str(OUTPUT_DIR / "yolo_bus.jpg"), annotated)
print("Saved annotated image:", OUTPUT_DIR / "yolo_bus.jpg")
