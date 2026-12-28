"""Check geo-shaketable-drift-001 from the video alone, using OpenCV and NumPy.

Usage: python check_motion.py input.mp4 > answer.json
The diagnostics on stderr bound the full-window spectral peaks and relative
roof gains, conditional on these tracks and a specified position perturbation.
"""

import argparse
import json
import sys

import cv2
import numpy as np

FPS = 30
BUILDINGS = ("short_left", "medium_center", "tall_right")
# Pixel boxes (left, right, top, bottom), upper limits excluded.
ROOFS = ((31, 220, 184, 209), (220, 419, 130, 154), (397, 637, 72, 97))
EDGES = ((37, 70, 337, 348, -1), (578, 617, 343, 350, 1))


def centroid(weights):
    columns = weights.sum(axis=0)
    if columns.sum() <= 0:
        raise ValueError("No tracking signal in region")
    return columns @ np.arange(len(columns)) / columns.sum()


def positions(gray):
    # Track both signed edge gradients. Fixed origins cancel under centering.
    ends = [centroid(np.maximum(sign * np.diff(gray[y0:y1, x0:x1], axis=1), 0))
            for x0, x1, y0, y1, sign in EDGES]
    roofs = [centroid(np.maximum(159 - gray[y0:y1, x0:x1], 0))
             for x0, x1, y0, y1 in ROOFS]
    return [np.mean(ends), *roofs]


def read_runs(movie):
    cap = cv2.VideoCapture(str(movie))
    tracks = []
    try:
        if not cap.isOpened() or not np.isclose(cap.get(cv2.CAP_PROP_FPS), FPS):
            raise ValueError("Expected a 30 fps video")
        for index in range(7 * 144):
            ok, frame = cap.read()
            if not ok or frame.shape[:2] != (480, 640):
                raise ValueError(f"Missing or invalid frame {index}")
            if index % 144 >= 24:  # Skip the 0.8 s title before each run.
                tracks.append(positions(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(float)))
        if cap.grab():
            raise ValueError("Unexpected frames after Run 7")
    finally:
        cap.release()
    return np.asarray(tracks).reshape(7, 120, 4)


def peak_bounds(table, eps):
    """Enclose all continuous-frequency global maxima on [0, FPS/2]."""
    w = np.hamming(table.shape[1])
    x = (table - np.average(table, weights=w, axis=1)[:, None]) * w
    n = 30000
    spectrum = np.abs(np.fft.rfft(x, n=n, axis=1))
    half = FPS / (2 * n)
    freq = np.fft.rfftfreq(n, 1 / FPS)
    # Center time without changing the magnitude. The triangle inequality
    # bounds the change from any frequency to its nearest grid sample.
    t = (np.arange(len(w)) - (len(w) - 1) / 2) / FPS
    grid_error = 2 * np.pi * half * (np.abs(x) @ np.abs(t))
    # Weighted demeaning is an orthogonal projection in the weighted norm.
    # By Cauchy-Schwarz each amplitude changes by <= eps * sum(w). Allow
    # this at both the observed maximum and a competing frequency.
    slack = grid_error + 2 * eps * w.sum()
    candidates = spectrum >= (spectrum.max(axis=1) - slack)[:, None]
    low = freq[candidates.argmax(axis=1)] - half
    high = freq[-1 - candidates[:, ::-1].argmax(axis=1)] + half
    return freq[spectrum.argmax(axis=1)], np.maximum(low, 0), np.minimum(high, FPS / 2)


def solve(runs, eps=0.02):
    """Use eps pixels per position as a stress test, not a camera error estimate."""
    table = runs[:, :, 0]
    base = table.std(axis=1)[:, None]
    if not np.all(base > eps):
        raise ValueError("Insufficient table motion")
    freq, lo, hi = peak_bounds(table, eps)
    order = freq.argsort()
    gaps = lo[order[1:]] - hi[order[:-1]]
    if not np.all(gaps > 0) or np.any(np.diff(freq[order].round(2)) <= 0):
        raise ValueError("Frequency order unresolved")

    drift = (runs[:, :, 1:] - table[:, :, None]).std(axis=1)
    # SD is a centered RMS norm. Its change is at most eps for each
    # position and at most 2*eps for the difference of two positions.
    lower = np.maximum(0, drift - 2 * eps) / (base + eps)
    upper = (drift + 2 * eps) / (base - eps)
    winners = (drift / base).argmax(axis=0)
    cols = np.arange(len(BUILDINGS))
    upper[winners, cols] = -np.inf
    margins = lower[winners, cols] - upper.max(axis=0)
    if not np.all(margins > 0):
        raise ValueError("Resonance choice unresolved")

    print(json.dumps({"stress_px": eps, "peak_bounds_hz": np.stack([lo, hi], axis=1).tolist(),
                      "min_gap_hz": float(gaps.min()), "gain_margins": margins.tolist()}),
          file=sys.stderr)
    return {"ascending_frequency_order": (order + 1).tolist(),
            "run_frequencies_hz": {str(i): round(float(f), 2) for i, f in enumerate(freq, 1)},
            "resonance_runs": dict(zip(BUILDINGS, (winners + 1).tolist()))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("movie")
    print(json.dumps(solve(read_runs(parser.parse_args().movie)), indent=2))
