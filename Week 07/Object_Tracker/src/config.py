from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = PROJECT_ROOT / "outputs"

WIDTH, HEIGHT, FPS, FRAMES = 640, 360, 25, 200
RADIUS = 18
NOISE = 35                       # strength of the random noise added to every frame
SEED = 42

# HSV limits for each object (OpenCV hue runs from 0 to 179)
OBJECTS = {
    "orange": {"bgr": (0, 140, 255), "low": (5, 110, 110), "high": (25, 255, 255)},
    "blue": {"bgr": (255, 90, 0), "low": (100, 110, 110), "high": (125, 255, 255)},
}
MIN_AREA = 150                   # smaller blobs are treated as noise
MAX_JUMP = 60                    # pixels an object can plausibly move between two frames
