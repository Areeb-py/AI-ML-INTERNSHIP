"""Measure the detector on the validation images and write the mAP report."""
import json
import shutil

import config

import pandas as pd
from ultralytics import YOLO


def main():
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(config.BEST_WEIGHTS))

    # conf=0.001 keeps almost every box: mAP is computed over ALL confidence levels
    metrics = model.val(
        data=str(config.DATASET_YAML), imgsz=config.IMAGE_SIZE, batch=config.BATCH,
        device="cpu", workers=0, conf=0.001, iou=0.7, plots=True,
        project=str(config.RUNS_DIR), name="val", exist_ok=True, verbose=False,
    )
    box = metrics.box
    scores = {
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
        "mAP50": round(float(box.map50), 4),
        "mAP50_95": round(float(box.map), 4),
        "inference_ms_per_image": round(metrics.speed["inference"], 1),
    }
    results = {"fine_tuned_pill_detector": scores}

    # Summarise training from Ultralytics' per-epoch log (results.csv)
    log = pd.read_csv(config.RUNS_DIR / "train" / "results.csv")
    log.columns = [c.strip() for c in log.columns]
    fitness = 0.1 * log["metrics/mAP50(B)"] + 0.9 * log["metrics/mAP50-95(B)"]   # how YOLO picks best.pt
    summary = {
        "epochs": int(len(log)),
        "image_size": config.IMAGE_SIZE,
        "best_epoch": int(log.loc[fitness.idxmax(), "epoch"]),
        "minutes": round(float(log["time"].iloc[-1]) / 60, 1) if "time" in log else None,
        "first_epoch_mAP50": round(float(log["metrics/mAP50(B)"].iloc[0]), 3),
    }
    (config.OUTPUTS_DIR / "training_summary.json").write_text(json.dumps(summary, indent=2))
    report = [
        "# Pill detector – mAP report", "",
        "Validation set: the dataset's `val` images.", "",
        "| Metric | Value | Meaning |", "|---|---:|---|",
        f"| Precision | {scores['precision']:.3f} | share of predicted boxes that are real pills |",
        f"| Recall | {scores['recall']:.3f} | share of real pills that were found |",
        f"| mAP@0.5 | {scores['mAP50']:.3f} | average precision when a box must overlap a pill by IoU ≥ 0.5 |",
        f"| mAP@0.5:0.95 | {scores['mAP50_95']:.3f} | the same, averaged over stricter IoU thresholds 0.5 … 0.95 |",
        f"| Inference | {scores['inference_ms_per_image']} ms | per image on this CPU |",
        "", "Curves: `PR_curve.png`, `F1_curve.png`, `confusion_matrix.png` in this folder.",
    ]
    (config.OUTPUTS_DIR / "map_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    (config.OUTPUTS_DIR / "metrics.json").write_text(json.dumps(results, indent=2))

    # Copy the most useful plots next to the report
    val_dir = config.RUNS_DIR / "val"
    for plot in ["BoxPR_curve.png", "BoxF1_curve.png", "confusion_matrix.png", "val_batch0_pred.jpg"]:
        if (val_dir / plot).exists():
            shutil.copy(val_dir / plot, config.OUTPUTS_DIR / plot.replace("Box", ""))
    train_dir = config.RUNS_DIR / "train"
    if (train_dir / "results.png").exists():
        shutil.copy(train_dir / "results.png", config.OUTPUTS_DIR / "training_curves.png")

    print("\n".join(report))
    print("\nSaved:", config.OUTPUTS_DIR / "map_report.md")


if __name__ == "__main__":
    main()
