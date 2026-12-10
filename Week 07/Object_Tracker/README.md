# Object Tracker — Week 07

Tracks an orange and a blue ball through a noisy 200-frame video. A small orange decoy stands still in the picture and a grey pillar hides whatever passes behind it. The video is generated, so the true positions are known and the error can be measured.

## Run

```powershell
python -m pip install -r requirements.txt
python src/main.py
```

## How it works

1. `make_video.py` writes the noisy video and the true positions.
2. `tracker.py` finds candidates in each frame: blur → HSV → colour mask → opening and closing → contours → centres.
3. The `Tracker` predicts where the object should be (last position + velocity) and takes the closest candidate within 60 pixels. If there is none, it keeps moving as predicted.
4. `main.py` compares three methods, draws `tracked.mp4`, `frame_120.jpg` and `paths.png`, and writes `results.json`.

## Results (400 positions)

| Method | Within the radius (18 px) | Mean error | Largest error | No position |
|---|---:|---:|---:|---:|
| Biggest blob, no cleaning | 94.5% | 9.8 px | 268 px | 9 |
| Biggest blob, cleaned mask | 94.2% | 10.4 px | 269 px | 8 |
| Tracker | 97.5% | 2.4 px | 28 px | 0 |

Taking the biggest blob jumps to the decoy while the ball is hidden. The tracker does not, because the decoy is too far from the predicted position. Cleaning the mask did not help here: the balls are large compared with the noise.

![Tracked frame](outputs/frame_120.jpg)
