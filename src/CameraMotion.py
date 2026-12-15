# CameraMotion.py

import cv2
import numpy as np


def estimate_transforms(video_path, scale=0.5, max_corners=400, quality=0.01,
                        min_distance=8, ransac_threshold=3.0, min_points=8):
    """
    Per-frame affine transforms into the coordinates of frame 0.

    Returns a list with one 2x3 float array per frame. T[t] maps a pixel in
    frame t to the matching pixel in frame 0, so positions from different
    frames can be compared without drone motion in between. Motion between
    consecutive frames is a similarity transform (shift, rotation, uniform
    scale) fit by RANSAC to tracked corner features. Players are a minority
    of the tracked points, so RANSAC treats them as outliers. When a frame
    pair has too few features the previous motion is reused as identity.
    """
    cap = cv2.VideoCapture(video_path)
    ok, frame = cap.read()
    if not ok:
        raise ValueError(f"Could not read {video_path}")

    def small_gray(img):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    S = np.diag([scale, scale, 1.0])
    S_inv = np.diag([1 / scale, 1 / scale, 1.0])

    prev = small_gray(frame)
    cumulative = np.eye(3)
    transforms = [cumulative[:2].copy()]
    n_fallback = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = small_gray(frame)

        motion = np.eye(3)               # current frame -> previous frame (small coords)
        pts = cv2.goodFeaturesToTrack(prev, max_corners, quality, min_distance)
        found = False
        if pts is not None and len(pts) >= min_points:
            nxt, status, _ = cv2.calcOpticalFlowPyrLK(prev, gray, pts, None)
            good = status.ravel() == 1
            if good.sum() >= min_points:
                M, _ = cv2.estimateAffinePartial2D(
                    nxt[good], pts[good], method=cv2.RANSAC,
                    ransacReprojThreshold=ransac_threshold)
                if M is not None:
                    motion = np.vstack([M, [0, 0, 1]])
                    found = True
        if not found:
            n_fallback += 1

        cumulative = cumulative @ (S_inv @ motion @ S)
        transforms.append(cumulative[:2].copy())
        prev = gray

    cap.release()
    if n_fallback:
        print(f"      camera motion: {n_fallback} of {len(transforms) - 1} frame pairs "
              "had too few features (treated as no motion)", flush=True)
    return transforms
