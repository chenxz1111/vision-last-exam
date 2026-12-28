"""Offline author check for bio-shoal-align-001, using the video alone.

Run with Python 3.11+, OpenCV, NumPy and SciPy:
    python check_alignment.py input.mp4 > answer.json

The diagnostic on stderr certifies a discrete optimum at the fitted geometry.
The camera fit is exploratory and local. It is not a calibration certificate.
"""

import argparse
import itertools
import json
import sys

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def components(image, background, overhead):
    """Dark foreground centroids weighted by squared contrast, without the ID strip."""
    delta = background - image
    _, labels, stats, _ = cv2.connectedComponentsWithStats((delta > 18).astype(np.uint8))
    points = []
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if area < 50:
            continue
        if overhead and (y + h / 2 > 790 or not 38 <= x + w / 2 <= 880):
            continue
        if not overhead and not 53 <= y + h / 2 <= 587:
            continue
        roi = np.s_[y : y + h, x : x + w]
        weight = np.where(labels[roi] == i, delta[roi] ** 2, 0.0)
        u = x + weight.sum(axis=0) @ np.arange(w) / weight.sum()
        v = y + weight.sum(axis=1) @ np.arange(h) / weight.sum()
        points.append((u, v, min(1.0, np.sqrt(area / 200))))
    return points


def detect(video, length, roi, overhead):
    frames = []
    for _ in range(8 * length):
        ok, frame = video.read()
        if not ok or frame.shape != (896, 1152, 3):
            raise ValueError("Expected the original 1152 by 896 film")
        frames.append(cv2.cvtColor(frame[roi], cv2.COLOR_BGR2GRAY))
    background = np.mean(frames, axis=0).astype(np.float32)
    points = [components(frame, background, overhead) for frame in frames]
    data = np.zeros((len(frames), max(map(len, points)), 3))
    for i, group in enumerate(points):
        if group:
            data[i, :len(group)] = group
    data = data.reshape(8, length, -1, 3)
    if np.any(data[..., 2].sum(axis=(1, 2)) == 0):
        raise ValueError("No foreground detections in a clip")
    return data


def geometry(top, beta):
    # A shared bilinear relation maps a top point to a front-view line.
    # The predicted horizontal coordinate depends on the observed front height.
    x = (top[..., 0] - 456) / 300
    y = (top[..., 1] - 400) / 400
    den = 1 - (beta[4] * y + beta[7] * x) / 300
    if np.any(den <= 0.1):
        raise ValueError("Unstable projective fit")
    return x, y, den


def match(top, front, beta, sigma):
    x, y, den = geometry(top, beta)
    p = (beta[0] + beta[1] * x + beta[2] * y) / den
    q = (beta[3] + beta[5] * x + beta[6] * y) / den
    k = np.arange(13)
    windows = front[:, k[:, None] + k[None, :]]
    u = windows[..., 0] - 576
    v = (windows[..., 1] - 300) / 300
    scores = []
    for i in range(8):
        # Axes: front clip, start, frame, overhead detection, front detection.
        error = p[i, :, :, None] + q[i, :, :, None] * v[..., None, :] - u[..., None, :]
        weight = top[i, :, :, 2, None] * windows[..., None, :, 2]
        sim = weight * np.exp(-0.5 * (error / sigma) ** 2)
        a = sim.max(axis=-1).sum(axis=(2, 3)) / top[i, :, :, 2].sum()
        b = sim.max(axis=-2).sum(axis=(2, 3)) / windows[..., 2].sum(axis=(2, 3))
        scores.append((a + b) / 2)
    cube = np.rint(1e6 * np.stack(scores)).astype(np.int64)
    rows, cols = linear_sum_assignment(cube.max(axis=2), maximize=True)
    starts = cube[rows, cols].argmax(axis=1)
    return int(cube[rows, cols, starts].sum()), cols, starts, cube


def refit(top, front, beta, initial, cols, starts, sigma):
    """Reweight all candidate detections in synchronized frames, then fit one map."""
    chosen = front[cols[:, None], starts[:, None] + np.arange(13)]
    x, y, den = geometry(top, beta)
    u = chosen[:, :, None, :, 0] - 576
    v = (chosen[:, :, None, :, 1] - 300) / 300
    x, y, v = np.broadcast_arrays(x[..., None], y[..., None], v)
    design = np.stack(
        [np.ones_like(x), x, y, v, y * u / 300, x * v, y * v, x * u / 300], axis=-1
    )
    target = np.broadcast_to(u, x.shape)
    error = (design @ beta - target) / den[..., None]
    sim = top[:, :, :, None, 2] * chosen[:, :, None, :, 2] * np.exp(-0.5 * (error / sigma) ** 2)
    mass = sim**2
    weights = mass / np.sqrt(
        (0.01 + mass.sum(axis=-1, keepdims=True)) * (0.01 + mass.sum(axis=-2, keepdims=True))
    )
    weights *= sim / den[..., None] ** 2
    a = design.reshape(-1, len(beta))
    w = weights.reshape(-1, 1)
    reg = 0.1 * np.eye(len(beta))
    return np.linalg.solve(a.T @ (w * a) + reg, a.T @ (w[:, 0] * target.ravel()) + reg @ initial)


def estimate(top, front, slope, scale):
    initial = np.array([10.0, scale, 0, 0, 300 * slope / scale, 0, 0, 0])
    beta = initial.copy()
    for sigma in (32, 24, 18, 12, 9, 7, 5):
        _, cols, starts, _ = match(top, front, beta, sigma)
        for _ in range(8):
            beta = refit(top, front, beta, initial, cols, starts, sigma)
    return match(top, front, beta, 5)


def certify(score, cols, starts, cube):
    """A distinct solution changes the pairing or at least one selected start."""
    rows = np.arange(8)
    best_edges = cube.max(axis=2)
    permutations = np.array(list(itertools.permutations(rows)))
    other = permutations[np.any(permutations != cols, axis=1)]
    pair_gap = score - int(best_edges[rows, other].sum(axis=1).max())
    # For fixed pairs, starts are independent. The best rival changes one row.
    local = cube[rows, cols].copy()
    local[rows, starts] = -1
    start_gap = int((cube[rows, cols, starts] - local.max(axis=1)).min())
    gap = min(pair_gap, start_gap)
    if gap <= 0 or not np.array_equal(cube[rows, cols, starts], best_edges[rows, cols]):
        raise ValueError("No unique discrete optimum at this fit")
    print(f"Fixed fit: pair gap {pair_gap}, start gap {start_gap}, joint gap {gap}", file=sys.stderr)


def solve(movie):
    video = cv2.VideoCapture(movie)
    try:
        top = detect(video, 13, np.s_[0:814, 120:1032], True)
        front = detect(video, 25, np.s_[104:704, 0:1152], False)
        if video.read()[0]:
            raise ValueError("Expected exactly 304 frames")
    finally:
        video.release()
    seeds = [(0, 360), (90, 360), (-90, 360), (45, 320), (90, 400)]
    runs = (estimate(top, front, *seed) for seed in seeds)
    best = max(runs, key=lambda r: r[0])
    certify(*best)
    _, cols, starts, _ = best
    return {"matches": {
        f"T{i + 1}": {"front": f"F{j + 1}", "start": int(starts[i]) + 1}
        for i, j in enumerate(cols)
    }}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("movie")
    cv2.setNumThreads(1)
    print(json.dumps(solve(parser.parse_args().movie)))
