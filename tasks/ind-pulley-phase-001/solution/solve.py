"""Estimate the effective pulse order and per-stroke observables from the supplied recording."""

import argparse
import csv
import json
import shutil
import subprocess
from fractions import Fraction as F
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy import signal

# Interpolate the orientation-free image calibration published in the protocol.
CALIBRATION = (
    ((0, 371, 245, 90, 16, 95), (5, 375, 245, 90, 16, 95), (20, 378, 239, 89, 16, 93)),
    (
        (64, 383, 237, 87, 15, 92),
        (70, 383, 245, 87, 15, 92),
        (75, 380, 254, 85, 15, 90),
        (78, 380, 262, 84, 15, 89),
        (82, 367, 282, 80, 16, 84),
        (86, 364, 287, 79, 16, 84),
    ),
    ((127, 353, 288, 78, 13, 83), (147, 359, 294, 78, 13, 83)),
    ((179, 367, 283, 79, 13, 83), (205, 371, 273, 79, 13, 83)),
    ((295, 393, 273, 79, 15, 87), (308, 394, 269, 80, 15, 86), (322, 395, 272, 81, 15, 85)),
)
START_MS = (160, 2350, 4420, 6220, 10160)


def ffmpeg():
    if executable := shutil.which("ffmpeg"):
        return executable
    raise FileNotFoundError("ffmpeg is required to decode input.mp4")


def envelope(video):
    raw = subprocess.check_output(
        [
            ffmpeg(),
            "-v",
            "error",
            "-i",
            str(video),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "48000",
            "-f",
            "f32le",
            "-",
        ]
    )
    x = np.frombuffer(raw, "<f4", count=633600).astype(np.float64)
    filt = signal.butter(4, (1500, 9000), btype="bandpass", fs=48000, output="sos")
    y = signal.sosfiltfilt(filt, x)
    rms = np.sqrt(np.mean(y.reshape(-1, 24) ** 2, axis=1))
    return np.convolve(rms, np.hanning(7) / 3, mode="same")


def pulses(v, distance=26, prominence=0.12, width_ms=300):
    out = []
    for ms in START_MS:
        a = ms * 2 + 300 - width_ms
        b = a + width_ms * 2
        p, _ = signal.find_peaks(v, distance=distance, prominence=prominence * v[a:b].max())
        out.append([int(i) for i in p if a <= i < b])
    return out


def frames(video):
    size = 852 * 480
    cmd = [
        ffmpeg(),
        "-v",
        "error",
        "-i",
        str(video),
        "-an",
        "-pix_fmt",
        "yuv420p",
        "-f",
        "rawvideo",
        "-",
    ]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        for i in range(396):
            raw = proc.stdout.read(size * 3 // 2)
            if len(raw) != size * 3 // 2:
                raise RuntimeError("incomplete video")
            for w, anchors in enumerate(CALIBRATION):
                if anchors[0][0] <= i <= anchors[-1][0]:
                    y = np.frombuffer(raw, "u1", count=size).reshape(480, 852)
                    cr = np.frombuffer(raw, "u1", offset=size * 5 // 4).reshape(240, 426)
                    yield w, i, y, cr
        if proc.stdout.read() or proc.wait():
            raise RuntimeError("unexpected video frame count or decoder failure")


def geometry(w, i):
    p = np.array(CALIBRATION[w]).T
    x, y, a, b, c = [np.interp(i, p[0], curve) for curve in p[1:]]
    return np.array([x, y]), np.array([[a, b], [b, c]])


def template_scores(y, cr, center, matrix, inner=9, outer=31, skin=145):
    def sums(d):
        return cv.boxFilter(y, cv.CV_32S, (d, d), normalize=False)

    # Positive local darkness, scaled by a common integer to avoid round-off.
    contrast = sums(outer) * inner**2 - sums(inner) * outer**2
    contrast[np.repeat(np.repeat(cr, 2, axis=0), 2, axis=1) > skin] = 0
    d = np.maximum(contrast, 0).astype(np.int64)
    angles = np.deg2rad(np.arange(0, 360, 0.5).reshape(5, -1))
    xy = np.stack((np.sin(angles), -np.cos(angles)), axis=2) @ matrix.T + center
    grid = np.rint(xy * 256).astype(np.int64)
    x, y = (grid // 256).transpose(2, 0, 1)
    dx, dy = (grid % 256).transpose(2, 0, 1)
    top = d[y, x] * (256 - dx) + d[y, x + 1] * dx
    bottom = d[y + 1, x] * (256 - dx) + d[y + 1, x + 1] * dx
    return (top * (256 - dy) + bottom * dy).sum(axis=0)


def track(observations, shift=(0, 0), **options):
    tracks = [{} for _ in CALIBRATION]
    rows = []
    for w, i, y, cr in observations:
        center, matrix = geometry(w, i)
        score = template_scores(y, cr, center + shift, matrix, **options)
        j = int(score.argmax())
        runner_up = int(np.partition(score, -2)[-2])
        if int(score[j]) <= runner_up:
            raise ValueError(f"non-unique optical match at frame {i}")
        seq = tracks[w]
        if not seq:
            seq[i] = j
        else:
            step = (j - seq[i - 1] + 72) % 144 - 72
            if abs(step) >= 72:
                raise ValueError("unwrapping ambiguous")
            seq[i] = seq[i - 1] + step
        rows.append([w + 1, i, j, seq[i], int(score[j]), runner_up])
    return tracks, rows


def interpolate(seq, ticks, shift):
    # Audio ticks count 0.5 ms. Angles returned in 1/400 degree units.
    out = []
    for t in ticks:
        i, r = divmod(3 * t, 200)
        i += shift
        out.append((200 - r) * seq[i] + r * (seq[i + 1] if r else seq[i]))
    return out


def fit(tracks, events):
    # Sum of within-stroke mean squared residuals, after fitting one intercept per stroke.
    # For any given shift the objective is A - 2*C*x + B*x^2, x = 360/order.
    ranked, certificate = [], []
    for shift in range(-5, 6):
        A = B = C = F(0)
        for seq, ticks in zip(tracks, events, strict=True):
            y = interpolate(seq, ticks, shift)
            n = len(ticks)
            if n < 2 or y[0] == y[-1]:
                raise ValueError("undetermined stroke")
            sign = 1 if y[-1] > y[0] else -1
            A += F(n * sum(a * a for a in y) - sum(y) ** 2, n * n * 400**2)
            B += F(n * n - 1, 12)
            C += sign * F(
                n * sum(i * a for i, a in enumerate(y)) - sum(range(n)) * sum(y), n * n * 400
            )
        if C <= 0:
            raise ValueError("nonpositive fitted slope")
        q0 = 360 * B / C
        floor_q = q0.numerator // q0.denominator
        choices = []
        # Strict monotonicity on either side of q0. Include neighbors for the runner-up.
        for q in range(max(1, floor_q - 1), max(3, floor_q + 3)):
            x = F(360, q)
            score = (A - 2 * C * x + B * x * x) / len(tracks)
            choices.append((score, shift, q))
        choices.sort()
        ranked.extend(choices[:2])
        certificate.append(
            {
                "frame_shift": shift,
                "sum_variance_theta": str(A),
                "sum_variance_index": str(B),
                "sum_covariance_signed": str(C),
                "continuous_optimal_order": float(q0),
                "best_two": [
                    {"order": q, "mse_exact": str(mse), "rms_deg": float(mse) ** 0.5}
                    for mse, _, q in choices[:2]
                ],
            }
        )
    ranked.sort()
    if ranked[0][0] == ranked[1][0]:
        raise ValueError("non-unique joint fit")
    best, shift, q = ranked[0]
    return (
        shift,
        q,
        {
            "lags": certificate,
            "min_mse_exact": str(best),
            "second_mse_exact": str(ranked[1][0]),
            "gap_mse_exact": str(ranked[1][0] - best),
            "runner_up": {"order": ranked[1][2], "frame_shift": ranked[1][1]},
        },
    )


def rounded(num, den):
    return (2 * num + den) // (2 * den)


def solve(tracks, events):
    shift, q, certificate = fit(tracks, events)
    strokes = {}
    for w, (seq, ticks) in enumerate(zip(tracks, events, strict=True), 1):
        theta = interpolate(seq, ticks, shift)
        delta = theta[-1] - theta[0]
        strokes[f"W{w}"] = {
            "peaks": len(ticks),
            "direction": "clockwise" if delta > 0 else "counterclockwise",
            "first_lug_phase_deg": rounded((theta[0] + 36 * 400) % (72 * 400), 400) % 72,
            "rpm": rounded(abs(delta) * 5, 6 * (ticks[-1] - ticks[0])),
        }
    return {"frame_shift": shift, "effective_order": q, "strokes": strokes}, certificate


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("answer", type=Path)
    parser.add_argument("--audit", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    events = pulses(envelope(args.video))
    tracks, rows = track(frames(args.video))
    answer, proof = solve(tracks, events)
    write_json(args.answer, answer)
    if args.audit:
        args.audit.mkdir(parents=True, exist_ok=True)
        write_json(args.audit / "ticks.json", events)
        write_json(args.audit / "certificate.json", proof)
        with (args.audit / "frames.csv").open("w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(
                ["stroke", "frame", "half_degree", "unwrapped_half_degree", "max_raw", "second_raw"]
            )
            wr.writerows(rows)


if __name__ == "__main__":
    main()
