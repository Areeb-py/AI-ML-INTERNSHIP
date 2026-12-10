# Week 07 – OpenCV: Images and Video

## Overview

This week covers classic computer vision with OpenCV: reading and changing images, colour spaces, filters, thresholds, edges, shapes and video. The operations are practised one by one and then combined in a program that tracks moving objects.

## Topics Covered

- Images as NumPy arrays, and OpenCV's BGR colour order.
- Colour spaces (grayscale, RGB, HSV) and colour masks.
- Filtering: average, Gaussian and median blur, sharpening.
- Thresholding: fixed, Otsu and adaptive.
- Edges, contours and bounding boxes.
- Morphology: erosion, dilation, opening and closing.
- Reading, processing and writing video; webcam input.
- Tracking an object from frame to frame.

## Practice Files

| File | What it covers |
|---|---|
| `sample_images.py` | Helper: finds the sample photos that ship with Ultralytics. |
| `image_basics.py` | Reading, cropping, resizing, flipping and drawing. |
| `color_spaces.py` | Grayscale, RGB and HSV; masking blue pixels. |
| `filtering.py` | Removing noise with three blurs; sharpening. |
| `thresholding.py` | Fixed, Otsu and adaptive thresholds compared. |
| `edges_contours.py` | Canny edges, contours, shape recognition, bounding boxes. |
| `morphology.py` | Cleaning a noisy mask. |
| `video_io.py` | Writing a video and finding a ball in it (`--webcam` for a camera). |

## Practical Project – Object Tracker

Tracks two coloured objects through a noisy video with a decoy and an obstacle, and measures the error against their true positions. See `Object_Tracker/README.md`.

| Method | Positions within the object's radius | Mean error |
|---|---:|---:|
| Biggest blob, no cleaning | 94.5% | 9.8 px |
| Biggest blob, cleaned mask | 94.2% | 10.4 px |
| Tracker | **97.5%** | **2.4 px** |

## Tools & Libraries

- Python
- OpenCV
- NumPy
- Matplotlib

## Key Learning Outcomes

- Understood how images are stored and changed as arrays.
- Learned when to use grayscale, RGB and HSV.
- Practised filtering, thresholding, edges, contours and morphology.
- Built a frame-by-frame video loop.
- Saw why tracking with a predicted position beats searching every frame from zero.

## Weekly Summary

Learned classic image and video processing with OpenCV and combined it in a tracker that keeps following objects past a decoy and behind an obstacle.
