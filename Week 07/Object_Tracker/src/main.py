"""Track both objects, draw the result, and measure the error against the true positions.

    python src/main.py
"""
import json
import time

import config

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import make_video
from tracker import Tracker, find_candidates


def read_frames():
    capture = cv2.VideoCapture(str(config.OUTPUTS / "input.mp4"))
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        yield frame
    capture.release()


def run(method):
    """method: 'biggest blob, no cleaning', 'biggest blob' or 'tracker'"""
    paths = {name: [] for name in config.OBJECTS}
    trackers = {name: Tracker() for name in config.OBJECTS}
    start = time.perf_counter()
    for frame in read_frames():
        for name, colour in config.OBJECTS.items():
            found = find_candidates(frame, colour["low"], colour["high"], clean=method != "biggest blob, no cleaning")
            if method == "tracker":
                point = trackers[name].update(found)
            else:
                point = np.array(max(found, key=lambda c: c[2])[:2]) if found else None
            paths[name].append(point)
    return paths, config.FRAMES / (time.perf_counter() - start)


def measure(paths, truth):
    errors, missing = [], 0
    for name, path in paths.items():
        for point, real in zip(path, truth[name]):
            if point is None:
                missing += 1
            else:
                errors.append(float(np.linalg.norm(point - np.array(real))))
    total = missing + len(errors)
    good = sum(e <= config.RADIUS for e in errors)
    return {"mean_error_px": round(float(np.mean(errors)), 2) if errors else None,
            "max_error_px": round(float(np.max(errors)), 1) if errors else None,
            "no_position": f"{missing}/{total}", "within_object_radius": f"{good / total:.1%}"}


def draw(paths):
    writer = cv2.VideoWriter(str(config.OUTPUTS / "tracked.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                             config.FPS, (config.WIDTH, config.HEIGHT))
    for i, frame in enumerate(read_frames()):
        for name, path in paths.items():
            trail = [tuple(int(v) for v in p) for p in path[max(0, i - 30):i + 1] if p is not None]
            for a, b in zip(trail, trail[1:]):
                cv2.line(frame, a, b, (255, 255, 255), 2)
            if trail:
                cv2.circle(frame, trail[-1], config.RADIUS + 4, (0, 255, 0), 2)
                cv2.putText(frame, name, (trail[-1][0] + 24, trail[-1][1]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        writer.write(frame)
        if i == 120:
            cv2.imwrite(str(config.OUTPUTS / "frame_120.jpg"), frame)
    writer.release()


def main():
    make_video.main()
    truth = json.loads((config.OUTPUTS / "truth.json").read_text())
    results, last = {}, None
    for method in ("biggest blob, no cleaning", "biggest blob", "tracker"):
        paths, fps = run(method)
        results[method] = {**measure(paths, truth), "frames_per_second": round(fps)}
        last = paths
        print(f"{method:<26} {results[method]}")
    draw(last)
    (config.OUTPUTS / "results.json").write_text(json.dumps(results, indent=2))

    plt.figure(figsize=(8, 4.5))
    for name, colour in (("orange", "tab:orange"), ("blue", "tab:blue")):
        real = np.array(truth[name])
        plt.plot(real[:, 0], real[:, 1], color=colour, linewidth=5, alpha=0.3, label=f"{name}: true path")
        found = np.array([p for p in last[name] if p is not None])
        plt.plot(found[:, 0], found[:, 1], color=colour, linewidth=1, label=f"{name}: tracked")
    plt.axvspan(400, 440, color="grey", alpha=0.3, label="pillar")
    plt.gca().invert_yaxis()
    plt.legend(fontsize=8)
    plt.title("True and tracked paths")
    plt.tight_layout()
    plt.savefig(config.OUTPUTS / "paths.png", dpi=120)


if __name__ == "__main__":
    main()
