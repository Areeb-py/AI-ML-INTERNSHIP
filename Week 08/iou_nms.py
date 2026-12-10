import numpy as np

# Boxes are written as [x1, y1, x2, y2]: top-left and bottom-right corners.


def iou(box_a, box_b):
    """Intersection over Union: overlap area divided by combined area."""

    # Corners of the overlapping rectangle
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    # If the boxes do not overlap, width or height is negative -> 0
    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def non_max_suppression(boxes, scores, iou_threshold=0.5):
    """Keep the best box and drop the others that overlap it too much."""

    order = np.argsort(scores)[::-1]      # highest score first
    keep = []

    while len(order) > 0:
        best = order[0]
        keep.append(int(best))

        # Compare the best box with every remaining box
        remaining = []
        for other in order[1:]:
            if iou(boxes[best], boxes[other]) < iou_threshold:
                remaining.append(other)    # different object: keep for later

        order = np.array(remaining, dtype=int)

    return keep


# The demo below only runs when this file is run directly,
# not when map_metric.py imports the iou() function from it.
if __name__ == "__main__":

    print("IoU examples")
    print("  identical boxes:      ", round(iou([0, 0, 10, 10], [0, 0, 10, 10]), 3))
    print("  half overlapping:     ", round(iou([0, 0, 10, 10], [5, 0, 15, 10]), 3))
    print("  small corner overlap: ", round(iou([0, 0, 10, 10], [8, 8, 18, 18]), 3))
    print("  no overlap:           ", round(iou([0, 0, 10, 10], [20, 20, 30, 30]), 3))

    # A detector usually predicts several overlapping boxes for one object.
    # Here: 3 boxes around a dog, 2 around a cat, 1 far away.
    boxes = np.array([
        [100, 100, 210, 210],   # dog, best
        [105, 98, 215, 205],    # dog, duplicate
        [95, 110, 200, 220],    # dog, duplicate
        [300, 120, 380, 200],   # cat, best
        [305, 125, 385, 210],   # cat, duplicate
        [500, 50, 540, 90],     # bird
    ])
    scores = np.array([0.92, 0.85, 0.70, 0.88, 0.60, 0.40])

    kept = non_max_suppression(boxes, scores, iou_threshold=0.5)

    print("\nNon-Maximum Suppression")
    print("  boxes before:", len(boxes))
    print("  boxes kept:  ", len(kept), "-> indices", kept)
    for index in kept:
        print(f"    box {index} {boxes[index].tolist()} score {scores[index]:.2f}")
