"""Video in OpenCV: write a video, read it back frame by frame, process each frame.

Run with no arguments to use a generated test video.
Run with  --webcam  to process your webcam instead (press q to stop).
"""
import sys
import time

import cv2
import numpy as np

from sample_images import OUTPUT_DIR

WIDTH, HEIGHT, FPS = 640, 360, 25
input_path = OUTPUT_DIR / "moving_ball.mp4"
output_path = OUTPUT_DIR / "moving_ball_tracked.mp4"

# mp4v is a codec that works on Windows without extra installs
fourcc = cv2.VideoWriter_fourcc(*"mp4v")

# ------------------------------------------------------------------
# 1. WRITE: create a 4-second video of an orange ball bouncing around
# ------------------------------------------------------------------
writer = cv2.VideoWriter(str(input_path), fourcc, FPS, (WIDTH, HEIGHT))

x, y, dx, dy = 100, 100, 7, 5

for _ in range(FPS * 4):
    frame = np.full((HEIGHT, WIDTH, 3), 40, dtype=np.uint8)
    cv2.circle(frame, (x, y), 30, (0, 140, 255), -1)       # orange in BGR
    writer.write(frame)

    x, y = x + dx, y + dy
    if not 30 < x < WIDTH - 30:
        dx = -dx
    if not 30 < y < HEIGHT - 30:
        dy = -dy

writer.release()
print("Wrote test video:", input_path)

# ------------------------------------------------------------------
# 2. READ and PROCESS: find the ball in every frame with a colour mask
# ------------------------------------------------------------------
use_webcam = "--webcam" in sys.argv
capture = cv2.VideoCapture(0 if use_webcam else str(input_path))

if not capture.isOpened():
    raise RuntimeError("Could not open the video source")

fps = capture.get(cv2.CAP_PROP_FPS) or FPS
width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

print(f"Source: {'webcam' if use_webcam else 'file'}, {width}x{height} at {fps:.0f} fps")

out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

frames = 0
found = 0
start = time.perf_counter()

while True:
    ok, frame = capture.read()         # ok is False at the end of the video
    if not ok:
        break

    frames += 1

    # Orange ball -> hue around 10-25 in OpenCV's HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (5, 120, 120), (25, 255, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        biggest = max(contours, key=cv2.contourArea)
        bx, by, bw, bh = cv2.boundingRect(biggest)
        cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)
        found += 1

    elapsed = time.perf_counter() - start
    cv2.putText(frame, f"frame {frames}  {frames / elapsed:.0f} fps", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    out.write(frame)

    if use_webcam:
        cv2.imshow("Tracking (press q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

capture.release()
out.release()
cv2.destroyAllWindows()

elapsed = time.perf_counter() - start
print(f"Processed {frames} frames in {elapsed:.2f} s ({frames / elapsed:.0f} frames per second)")
print(f"Ball found in {found} of {frames} frames")
print("Wrote tracked video:", output_path)
