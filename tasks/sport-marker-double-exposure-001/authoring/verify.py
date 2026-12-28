"""Independent certificate from the published displays using individual track supports.

No oracle or archive is read. Each track is propagated in isolation and then
pruned by one-to-one constraints at each panel. All relaxations are necessary
conditions, so singleton orders certify uniqueness.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components


def extract(panel):
    # Integral triangular substitution, first for every column and then for every row.
    img = panel.astype('int64')
    weights = [1, 3, 6, 9, 6, 3, 1]
    # The finite inverse can overflow on inconsistent data. Check by exact resynthesis.
    for mat in [img, img.T]:
        for j in range(512 - 6):
            if mat[j].any():
                for k, w in enumerate(weights[1:], 1):
                    mat[j + k] -= w * mat[j]
    assert img.min() >= 0 and img.max() <= 78 and img.sum() == 78
    y, x = np.where(img)
    points = np.repeat(np.column_stack([x + 3, y + 3]), img[y, x], axis=0)
    again = np.zeros((512, 512), int)
    for i, j in points:
        again[j - 3:j + 4, i - 3:i + 4] += np.outer(weights, weights)
    assert np.array_equal(again, panel)
    return points


def inputs(folder, key):
    with (folder / f'{key}_start.csv').open() as handle:
        init = [[int(x) for x in row] for row in list(csv.reader(handle))[1:]]
    assert [r[0] for r in init] == list(range(1, 40))
    checks = list(map(int, (folder / f'{key}_panels.csv').read_text().splitlines()[1:]))
    obs = []
    for p in range(1, 11):
        with Image.open(folder / f'{key}{p:02d}.png') as handle:
            page = np.asarray(handle)
        for r in (0, 512, 1024, 1536):
            for c in (0, 512, 1024, 1536):
                obs.append(extract(page[r:r + 512, c:c + 512]))
    return init, np.array(obs), checks


def track_support(seed, obs, allowed, twice):
    # State holds (penultimate,last) for each axis. All coordinates are Python ints.
    initial = tuple(zip(seed[1:4], seed[4:7]))
    times = [(-1, 0)] * 3
    states = {initial}
    transitions = []
    for t, view in enumerate(obs, 1):
        axes = ((0, 1), (1, 2), (2, 0))[(t - 1) % 3]
        edges = defaultdict(list)
        js = np.flatnonzero(allowed[t - 1])
        pixels = view[js].tolist()
        for old in states:
            bounds = []
            for axis in axes:
                a, b = times[axis]
                u, v = old[axis]
                gap = b - a
                pred = gap * v + (t - b) * (v - u)
                cap = (twice * gap * (t - b)) // 2
                bounds.append(((pred - cap + gap - 1) // gap, (pred + cap) // gap))
            (l0, h0), (l1, h1) = bounds
            for k, (x, y) in enumerate(pixels):
                if l0 <= x <= h0 and l1 <= y <= h1:
                    new = list(old)
                    for i, c in zip(axes, (x, y)):
                        new[i] = old[i][1], c
                    edges[tuple(new)].append((old, js[k]))
        if not edges:
            raise ValueError('inconsistent track')
        transitions.append(edges)
        states = set(edges)
        for i in axes:
            times[i] = times[i][1], t
    good = np.zeros_like(allowed)
    for t in range(len(obs) - 1, -1, -1):
        prev = set()
        for s in states:
            for older, j in transitions[t][s]:
                prev.add(older)
                good[t, j] = True
        states = prev
    return good


def prove(init, obs, twice):
    obs = np.repeat(obs, 2, axis=0)
    allowed = np.ones((39, len(obs), 78), bool)
    counts = []
    while True:
        before = allowed.sum()
        for i, target in enumerate(init):
            allowed[i] = track_support(target, obs, allowed[i], twice)
        individual = int(allowed.sum())
        for t in range(0, len(obs), 2):
            choices = np.vstack([allowed[:, t, :], allowed[:, t + 1, :]])
            row, col = linear_sum_assignment(~choices)
            if not choices[row, col].all():
                raise ValueError('no complete assignment')
            # Relative to one perfect matching, another allowed edge must lie on a cycle.
            _, labels = connected_components(choices[:, col], connection='strong')
            choices[:, col] &= labels[:, None] == labels[None, :]
            allowed[:, t, :] = choices[:39]
            allowed[:, t + 1, :] = choices[39:]
        counts.append([individual, int(allowed.sum())])
        if allowed.sum() == before:
            break
    return allowed, counts


if __name__ == '__main__':
    result = {}
    for key in 'AB':
        seed, obs, checks = inputs(Path(sys.argv[1]), key)
        for half_units in range(2045):
            try:
                a, counts = prove(seed, obs, half_units)
                print(key, half_units / 2, counts, file=sys.stderr)
            except ValueError:
                continue
            break
        else:
            raise RuntimeError("no feasible support")
        p = np.array(checks) - 1
        supports = np.concatenate([a[:, 2 * p, :], a[:, 2 * p + 1, :]], axis=0)
        print(key, 'extra', int(supports.sum() - 78 * len(checks)), file=sys.stderr)
        assert np.all(supports.sum(axis=0) == 1) and np.all(supports.sum(axis=2) == 1)
        codes = np.r_[1:40, -1:-40:-1]
        result[key] = codes[supports.argmax(axis=0)].tolist()
    print(json.dumps(result))
