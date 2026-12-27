"""Read just the public prompt and eight clips. Requires Python 3.11, NumPy and FFmpeg."""
import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from functools import cache
from pathlib import Path

import numpy as np

TASK = Path(__file__).resolve().parents[2]
KEYS = ("L", "S1", "↑", "↓", "→")
DISKS = ((381, 102, 12), (377, 158, 12), (361, 225, 15), (280, 102, 12), (330, 126, 12))


def recipes(prompt):
    for line in prompt.splitlines():
        if re.match(r"^- \*\*`R\d\d`\*\*:", line):
            name, *moves = re.findall(r"`([^`]+)`", line)
            rows = []
            jumped = False
            for move in moves:
                if "AIR" in move and not jumped:
                    rows.append({"↑"})
                    jumped = True
                if move == "IN AIR:":
                    continue
                move = move.removeprefix("↳ ").removesuffix(" (AIR)")
                rows.append({"S1", "L"} if move == "SUPER 1" else set(move.split(" + ")))
            yield name, np.array([[key in row for row in rows] for key in KEYS])


def chroma(path, ffmpeg):
    data = subprocess.check_output([
        ffmpeg, "-v", "error", "-i", str(path), "-vsync", "0",
        "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"
    ])
    raw = np.frombuffer(data, np.uint8).reshape(216, 465, 710)
    cb, cr = raw[:, 310:].reshape(216, 2, 155, 355).transpose(1, 0, 2, 3)
    return cr.astype(np.int16) - cb


def observations(delta):
    rows = []
    for x, y, r in DISKS:
        dy, dx = np.mgrid[-r:r+1, -r:r+1]
        inside = dx * dx + dy * dy <= r * r
        values = delta[:, (y + dy[inside]) // 2, (x + dx[inside]) // 2]
        covered = 4 * (values >= 12).sum(axis=1) >= 3 * values.shape[1]
        rows.append(covered[:-2] & covered[1:-1] & covered[2:])
    return np.array(rows)


def fields(rows):
    light, special, jump, down, right = rows
    markers = np.flatnonzero(light | special)
    assert len(markers)
    start, end = markers[0], markers[-1]
    lateral = 0
    if (right & special).any():
        lateral = 1 if right[special.argmax()] else 2
    return tuple(map(int, (
        special.any(), light[start] and not special[start], jump[:end+1].any(),
        down[:start+1].any(), lateral, (light & special).any()
    )))


def count_assignments(costs):
    """Return the complete cost histogram and a minimizing assignment."""
    @cache
    def visit(used):
        i = used.bit_count()
        if i == len(costs):
            return Counter({0: 1}), ()
        counts = Counter()
        best = None
        for j, cost in enumerate(costs[i]):
            if used & (1 << j):
                continue
            subcounts, suffix = visit(used | (1 << j))
            for subcost, n in subcounts.items():
                counts[cost + subcost] += n
            candidate = (cost + min(subcounts), (j,) + suffix)
            if best is None or candidate < best:
                best = candidate
        return counts, best[1]

    result = visit(0)
    visit.cache_clear()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    profiles = {name: fields(rows) for name, rows in recipes(
        (TASK / "instruction.md").read_text(encoding="utf-8")
    )}
    assert len(profiles) == 12
    clips = {}
    for i in range(1, 9):
        name = f"combo_{i:02}"
        path = TASK / "environment" / "assets" / f"{name}.mp4"
        clips[name] = fields(observations(chroma(path, args.ffmpeg)))
    costs = [[sum(x != y for x, y in zip(a, b)) for b in profiles.values()]
             for a in clips.values()]
    counts, match = count_assignments(costs)
    assert sum(counts.values()) == 19_958_400
    assert counts[min(counts)] == 1, "Tied minimum"
    print(json.dumps({"clips": clips, "recipes": profiles, "costs": costs,
                      "histogram": dict(sorted(counts.items()))}), file=sys.stderr)
    names = list(profiles)
    print(json.dumps({"matches": {k: names[j] for k, j in zip(clips, match)}}))


if __name__ == "__main__":
    main()
