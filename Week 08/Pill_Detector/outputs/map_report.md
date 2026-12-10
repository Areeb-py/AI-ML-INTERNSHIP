# Pill detector – mAP report

Validation set: the dataset's `val` images.

| Metric | Value | Meaning |
|---|---:|---|
| Precision | 0.977 | share of predicted boxes that are real pills |
| Recall | 0.990 | share of real pills that were found |
| mAP@0.5 | 0.993 | average precision when a box must overlap a pill by IoU ≥ 0.5 |
| mAP@0.5:0.95 | 0.777 | the same, averaged over stricter IoU thresholds 0.5 … 0.95 |
| Inference | 39.3 ms | per image on this CPU |

Curves: `PR_curve.png`, `F1_curve.png`, `confusion_matrix.png` in this folder.
