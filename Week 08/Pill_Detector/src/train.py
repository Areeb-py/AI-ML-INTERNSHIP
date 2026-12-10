"""Fine-tune a COCO-pretrained YOLO11n to detect pills (transfer learning, as in Week 06)."""
import shutil
import time

import config

from ultralytics import YOLO


def main():
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Starts from COCO weights; the 80-class head is replaced by a 1-class head automatically
    model = YOLO(str(config.BASE_WEIGHTS))

    start = time.perf_counter()
    model.train(
        data=str(config.DATASET_YAML),
        epochs=config.EPOCHS,
        imgsz=config.IMAGE_SIZE,
        batch=config.BATCH,
        device="cpu",
        workers=0,                 # data loading in the main process (most reliable on Windows)
        seed=config.SEED,
        deterministic=True,
        project=str(config.RUNS_DIR),
        name="train",
        exist_ok=True,
        plots=True,                # saves training curves and example batches
        verbose=False,
    )
    minutes = (time.perf_counter() - start) / 60

    best = config.RUNS_DIR / "train" / "weights" / "best.pt"
    shutil.copy(best, config.BEST_WEIGHTS)
    print(f"\nTraining took {minutes:.1f} minutes")
    print("Best weights copied to:", config.BEST_WEIGHTS)


if __name__ == "__main__":
    main()
