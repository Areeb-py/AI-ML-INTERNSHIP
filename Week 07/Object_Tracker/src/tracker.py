"""Find coloured objects in a frame and follow them from frame to frame."""
import config

import cv2
import numpy as np

KERNEL = np.ones((5, 5), np.uint8)


def find_candidates(frame, low, high, clean=True):
    """blur -> HSV -> colour mask -> morphology -> contours -> centres"""
    image = cv2.GaussianBlur(frame, (7, 7), 0) if clean else frame
    mask = cv2.inRange(cv2.cvtColor(image, cv2.COLOR_BGR2HSV), low, high)
    if clean:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)      # remove specks
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL)     # fill holes
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area >= config.MIN_AREA:
            m = cv2.moments(contour)
            found.append((m["m10"] / m["m00"], m["m01"] / m["m00"], area))
    return found


class Tracker:
    """Follows one object: the closest candidate to the predicted position wins."""

    def __init__(self):
        self.position = None
        self.velocity = np.zeros(2)
        self.missed = 0

    def update(self, candidates):
        if self.position is None:
            if not candidates:
                return None
            self.position = np.array(max(candidates, key=lambda c: c[2])[:2])     # start with the biggest
            return self.position

        predicted = self.position + self.velocity
        near = [np.array(c[:2]) for c in candidates
                if np.linalg.norm(np.array(c[:2]) - predicted) < config.MAX_JUMP]
        if near:
            new = min(near, key=lambda c: np.linalg.norm(c - predicted))
            if self.missed == 0:
                self.velocity = 0.7 * self.velocity + 0.3 * (new - self.position)
            self.position, self.missed = new, 0
        else:
            self.position, self.missed = predicted, self.missed + 1               # hidden: keep moving
        return self.position
