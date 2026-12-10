# Pill Detector — Week 08

A custom object detector that finds pills in images and video. A YOLO11n model pretrained on COCO is fine-tuned on the Ultralytics **medical-pills** dataset (a class COCO does not have), measured with mAP, and run frame by frame on video with an OpenCV pipeline that draws boxes, counts pills and shows the frames per second.

## Dataset

| Split | Images | Labelled pills |
|---|---:|---:|
| Train | 92 | 1,623 |
| Validation | 23 | 399 |

Frames of 1920 × 1080 pixels from a video of pills in blister packs. Labels are in YOLO format: one `.txt` per image, one line per pill: `class x_center y_center width height` (all between 0 and 1).

## Setup (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On this computer the libraries are already installed globally, so this step is optional.

## Run order

From the project folder:

```powershell
python src/download_data.py
python src/train.py
python src/evaluate.py
python src/video_pipeline.py
```

| Step | What it does | Creates |
|---|---|---|
| `download_data.py` | Downloads the YOLO11n weights and the dataset, writes `medical-pills.yaml` | `models/yolo11n.pt`, `data/medical-pills/` |
| `train.py` | Fine-tunes for 30 epochs at 416 × 416 on the CPU (about 15 minutes) | `models/pill_detector.pt`, `runs/train/` |
| `evaluate.py` | Validation metrics and plots, mAP report | `outputs/map_report.md`, `metrics.json`, curves |
| `video_pipeline.py` | Builds a demo video from the validation images and detects pills in every frame | `outputs/detections.mp4`, `video_stats.json` |

Other video sources:

```powershell
python src/video_pipeline.py --source 0              # webcam, press q to stop
python src/video_pipeline.py --source my_video.mp4 --show
```

## Results

| Metric | Value |
|---|---:|
| Precision | 0.977 |
| Recall | 0.990 |
| mAP@0.5 | 0.993 |
| mAP@0.5:0.95 | 0.777 |
| Training time (CPU) | ~15 minutes |
| Video speed (CPU) | 19.1 FPS (52 ms per frame) |

The detector finds almost every pill; mAP@0.5:0.95 is lower because it also rewards pixel-perfect box edges. See `outputs/map_report.md`, `outputs/PR_curve.png` and `outputs/val_batch0_pred.jpg`.

## Project structure

```text
Pill_Detector/
├── data/medical-pills/    images/ and labels/ (train, val)
├── models/                yolo11n.pt and pill_detector.pt
├── runs/                  Ultralytics training and validation logs
├── outputs/               report, curves, videos
└── src/
    ├── config.py
    ├── download_data.py
    ├── train.py
    ├── evaluate.py
    └── video_pipeline.py
```

## Notes

- `config.py` sets `YOLO_OFFLINE=1`, so Ultralytics sends no usage statistics and downloads nothing by itself.
- The demo video is made from the validation images, so it demonstrates the pipeline rather than testing accuracy on new data.
- Video speed depends heavily on the CPU and on what else is running; a GPU is typically 10–50× faster.
