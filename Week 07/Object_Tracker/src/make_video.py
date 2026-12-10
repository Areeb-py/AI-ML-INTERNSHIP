"""Create a noisy test video whose true object positions are known."""
import json

import config

import cv2
import numpy as np


def true_positions():
    t = np.arange(config.FRAMES)
    return {
        "orange": np.stack([80 + 2.4 * t, 180 + 90 * np.sin(t / 18)], axis=1),
        "blue": np.stack([560 - 2.2 * t, 180 + 100 * np.cos(t / 25)], axis=1),
    }


def main():
    config.OUTPUTS.mkdir(exist_ok=True)
    rng = np.random.default_rng(config.SEED)
    positions = true_positions()
    writer = cv2.VideoWriter(str(config.OUTPUTS / "input.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                             config.FPS, (config.WIDTH, config.HEIGHT))
    for i in range(config.FRAMES):
        frame = np.full((config.HEIGHT, config.WIDTH, 3), 60, np.uint8)
        # A small orange decoy that never moves: the tracker must not jump to it
        cv2.rectangle(frame, (300, 20), (316, 36), config.OBJECTS["orange"]["bgr"], -1)
        for name, path in positions.items():
            cv2.circle(frame, tuple(int(v) for v in path[i]), config.RADIUS, config.OBJECTS[name]["bgr"], -1)
        # A grey pillar hides whatever passes behind it
        cv2.rectangle(frame, (400, 0), (440, config.HEIGHT), (90, 90, 90), -1)
        noisy = frame + rng.normal(0, config.NOISE, frame.shape)
        writer.write(np.clip(noisy, 0, 255).astype(np.uint8))
    writer.release()
    (config.OUTPUTS / "truth.json").write_text(json.dumps({k: v.tolist() for k, v in positions.items()}))
    print("Wrote input.mp4 with", config.FRAMES, "frames")


if __name__ == "__main__":
    main()
