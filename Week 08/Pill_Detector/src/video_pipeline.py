"""Real-time detection on video with OpenCV.

    python src/video_pipeline.py                 # makes a demo video from the val images, then runs on it
    python src/video_pipeline.py --source 0      # your webcam (press q to stop)
    python src/video_pipeline.py --source my_video.mp4

Every frame goes: OpenCV reads it -> YOLO detects pills -> OpenCV draws boxes,
the pill count and the frames-per-second -> the frame is shown and/or saved.
"""
import argparse
import json
import time

import cv2
import numpy as np

import config

from ultralytics import YOLO


def make_demo_video(seconds_per_image=2, fps=15, size=(640, 480)):
    """No pill video available offline, so build one: slowly zoom across each val image."""
    images = sorted((config.DATASET_DIR / "images" / "val").glob("*.jpg"))[:8]
    writer = cv2.VideoWriter(str(config.DEMO_VIDEO), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    for path in images:
        image = cv2.imread(str(path))
        h, w = image.shape[:2]
        frames = seconds_per_image * fps
        for i in range(frames):
            zoom = 1.0 + 0.25 * i / frames                 # 1.0x -> 1.25x
            crop_w, crop_h = int(w / zoom), int(h / zoom)
            x = (w - crop_w) * i // frames                 # drift left to right
            y = (h - crop_h) // 2
            frame = cv2.resize(image[y:y + crop_h, x:x + crop_w], size)
            writer.write(frame)

    writer.release()
    print(f"Demo video: {len(images)} images, {len(images) * seconds_per_image} s -> {config.DEMO_VIDEO}")
    return str(config.DEMO_VIDEO)


def draw(frame, result, fps):
    for box, conf in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist()):
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.putText(frame, f"pill {conf:.2f}", (x1, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 2)

    banner = f"pills: {len(result.boxes)}   {fps:.1f} FPS"
    cv2.rectangle(frame, (0, 0), (260, 32), (0, 0, 0), -1)
    cv2.putText(frame, banner, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=None, help="video file, or 0 for the webcam")
    parser.add_argument("--show", action="store_true", help="show a live window")
    args = parser.parse_args()

    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    source = args.source if args.source is not None else make_demo_video()
    webcam = str(source).isdigit()

    capture = cv2.VideoCapture(int(source) if webcam else source)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    fps_in = capture.get(cv2.CAP_PROP_FPS) or 15
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    output_path = config.OUTPUTS_DIR / "detections.mp4"
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (width, height))

    model = YOLO(str(config.BEST_WEIGHTS))
    frame_times, counts = [], []

    while True:
        ok, frame = capture.read()
        if not ok:
            break

        start = time.perf_counter()
        result = model.predict(frame, imgsz=config.IMAGE_SIZE, conf=config.CONFIDENCE,
                               device="cpu", verbose=False)[0]
        frame_times.append(time.perf_counter() - start)
        counts.append(len(result.boxes))

        # Smooth the FPS over the last 10 frames so the number does not flicker
        fps = len(frame_times[-10:]) / sum(frame_times[-10:])
        writer.write(draw(frame, result, fps))

        if webcam or args.show:
            cv2.imshow("Pill detector (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    capture.release()
    writer.release()
    cv2.destroyAllWindows()

    times = np.array(frame_times)
    stats = {
        "source": str(source), "source_fps": round(fps_in), "frames": len(times),
        "ms_per_frame": round(float(times.mean()) * 1000, 1), "fps": round(float(1 / times.mean()), 1),
        "avg_pills": round(float(np.mean(counts)), 1), "max_pills": int(max(counts)),
    }
    (config.OUTPUTS_DIR / "video_stats.json").write_text(json.dumps(stats, indent=2))

    print(f"Frames processed: {len(times)}")
    print(f"Average detection time: {times.mean() * 1000:.1f} ms per frame -> {1 / times.mean():.1f} FPS")
    print(f"Pills per frame: average {np.mean(counts):.1f}, max {max(counts)}")
    print("Saved:", output_path)


if __name__ == "__main__":
    main()
