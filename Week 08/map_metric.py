"""Average Precision (AP) and mAP for object detection, computed by hand.

A detection counts as correct (true positive) when its IoU with an unused
ground-truth box of the same class is at least the threshold (0.5 here).
"""
import numpy as np

from iou_nms import iou


def average_precision(detections, ground_truth, iou_threshold=0.5):
    """detections: list of (image_id, score, box); ground_truth: {image_id: [boxes]}."""

    total_objects = sum(len(b) for b in ground_truth.values())
    used = {image: [False] * len(b) for image, b in ground_truth.items()}

    # Go through detections from most to least confident
    detections = sorted(detections, key=lambda d: d[1], reverse=True)

    true_positive = []
    for image, score, box in detections:
        best_iou, best_index = 0.0, -1
        for index, gt_box in enumerate(ground_truth.get(image, [])):
            overlap = iou(box, gt_box)
            if overlap > best_iou:
                best_iou, best_index = overlap, index

        if best_iou >= iou_threshold and not used[image][best_index]:
            used[image][best_index] = True      # each object can be matched once
            true_positive.append(1)
        else:
            true_positive.append(0)             # wrong place, or a duplicate

    tp = np.cumsum(true_positive)
    fp = np.cumsum([1 - t for t in true_positive])

    recall = tp / total_objects
    precision = tp / (tp + fp)

    # Area under the precision-recall curve (all-point interpolation):
    # make precision never increase as recall grows, then sum the rectangles.
    r = np.concatenate([[0.0], recall, [1.0]])
    p = np.concatenate([[1.0], precision, [0.0]])
    for i in range(len(p) - 2, -1, -1):
        p[i] = max(p[i], p[i + 1])
    steps = np.where(r[1:] != r[:-1])[0]
    ap = np.sum((r[steps + 1] - r[steps]) * p[steps + 1])

    return ap, precision, recall


# Two images. Ground truth: where the objects really are.
ground_truth = {
    "cat": {"img1": [[10, 10, 50, 50]], "img2": [[60, 60, 100, 100], [5, 5, 30, 30]]},
    "dog": {"img1": [[100, 20, 160, 80]], "img2": [[120, 120, 180, 180]]},
}

# The model's detections: (image, confidence, box)
detections = {
    "cat": [
        ("img1", 0.95, [12, 11, 51, 49]),     # good
        ("img2", 0.90, [62, 58, 99, 102]),    # good
        ("img2", 0.60, [70, 70, 120, 120]),   # poor overlap -> false positive
        ("img2", 0.40, [6, 4, 31, 29]),       # good, but low confidence
    ],
    "dog": [
        ("img1", 0.85, [98, 22, 158, 82]),    # good
        ("img2", 0.70, [10, 150, 50, 190]),   # wrong place -> false positive
    ],
}

aps = []
for class_name in ground_truth:
    ap, precision, recall = average_precision(detections[class_name], ground_truth[class_name])
    aps.append(ap)
    print(f"Class '{class_name}':")
    print("  precision after each detection:", np.round(precision, 2).tolist())
    print("  recall after each detection:   ", np.round(recall, 2).tolist())
    print(f"  AP@0.5 = {ap:.3f}\n")

print(f"mAP@0.5 (mean over classes) = {np.mean(aps):.3f}")

# mAP@0.5:0.95 averages AP over stricter and stricter IoU thresholds
strict = []
for threshold in np.arange(0.5, 1.0, 0.05):
    per_class = [average_precision(detections[c], ground_truth[c], threshold)[0] for c in ground_truth]
    strict.append(np.mean(per_class))
print(f"mAP@0.5:0.95 (also averaged over 10 IoU thresholds) = {np.mean(strict):.3f}")
