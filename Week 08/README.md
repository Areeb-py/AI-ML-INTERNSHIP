# Week 08 – Object Detection with YOLO

## Overview

Object detection finds what is in an image and where. This week implements the detection metrics by hand and trains a custom YOLO detector that runs on video.

## Topics Covered

- Bounding boxes, IoU and Non-Maximum Suppression.
- Precision, recall, AP and mAP for detection.
- How YOLO predicts boxes in one pass.
- YOLO dataset format and custom training.
- Real-time inference on video.

## Practice Files

| File | What it covers |
|---|---|
| `sample_images.py` | Helper: sample photos and the YOLO11n weights. |
| `iou_nms.py` | IoU and Non-Maximum Suppression from scratch. |
| `map_metric.py` | Average Precision and mAP by hand. |
| `yolo_pretrained.py` | A COCO-pretrained YOLO11n on a photo. |

## Practical Project – Pill Detector

A custom YOLO detector for pills (a class COCO does not contain), with an mAP report and an OpenCV video pipeline. See `Pill_Detector/README.md`.

| Metric | Value |
|---|---:|
| Precision / Recall | 97.7% / 99.0% |
| mAP@0.5 | 0.993 |
| mAP@0.5:0.95 | 0.777 |
| Video speed on CPU | 19.1 FPS |

## Tools & Libraries

- Python
- Ultralytics YOLO
- OpenCV
- PyTorch
- NumPy
- Pandas

## Key Learning Outcomes

- Implemented IoU, NMS and mAP from scratch.
- Understood the YOLO label format.
- Fine-tuned a pretrained detector on a new class with under 100 images.
- Measured accuracy with mAP and speed in frames per second.

## Weekly Summary

Learned how detectors work and are scored, and trained a pill detector that reaches mAP@0.5 of 0.993 and runs in real time on the 15 FPS demo video.
