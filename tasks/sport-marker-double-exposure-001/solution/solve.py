"""Exact reconstruction from double-exposure point displays."""
from pathlib import Path
import json
import sys

import numpy as np
from PIL import Image


def choices(ok, pts, allused):
    """Place 39 markers and pass every unused copy to the next exposure."""
    if not ok.any(axis=1).all() or (allused and not ok.any(axis=0).all()):
        return
    order = np.argsort(ok.sum(axis=1))
    choices = [np.flatnonzero(ok[i]).tolist() for i in order]
    used = np.zeros(len(pts), bool)
    choice = np.empty(len(order), int)
    vals = list(map(tuple, pts))

    def rec(k):
        if k == len(order):
            yield pts[choice], pts[~used]
            return
        prev = None
        for j in choices[k]:
            if used[j] or vals[j] == prev:
                continue
            prev = vals[j]
            used[j] = True
            choice[order[k]] = j
            yield from rec(k + 1)
            used[j] = False
    yield from rec(0)


def track(initial, pairs, checks, limit, signs=None):
    """Test a bound of limit/2 grid cells per sample on speed changes."""
    previous = np.repeat([[-1], [0]], 3, axis=1)
    states = {(initial.tobytes(), None): (initial, None, {}, 1)}
    stats = []
    forward = {}
    resolved = {}
    for t in range(1, 2 * len(pairs) + 1):
        axes = [(t - 1) % 3, t % 3]
        v, w = previous[:, axes]
        fresh = t % 2 == 1
        new = {}
        for a, left, history, count in states.values():
            spots = pairs[(t - 1) // 2] if fresh else left
            q, r = a[:, :, axes]
            d = (w - v) * spots[None, :, :] - ((t - v) * r - (t - w) * q)[:, None, :]
            # Exact change of signed velocity, clearing both positive time gaps.
            ok = (2 * np.abs(d) <= limit * (w - v) * (t - w)).all(axis=2)
            for points, rest in choices(ok, spots, not fresh):
                b = a.copy()
                b[0][:, axes] = r
                b[1][:, axes] = points
                record = history
                if not fresh and t // 2 in checks:
                    old_axes = [(t - 2) % 3, (t - 1) % 3]
                    first = a[1][:, old_axes]
                    rank = order_pair(first, points)
                    record = dict(history)
                    record[t // 2] = {rank}
                # The second exposure must consume all unused first-exposure spots.
                key = (b.tobytes(), rest.tobytes())
                total = count
                if key in new:
                    _, _, old, more = new[key]
                    total += more
                    record = {i: vals | old[i] for i, vals in record.items()}
                new[key] = (b, rest, record, total)
        if not new:
            raise ValueError(t)
        states = new
        previous[0, axes] = w
        previous[1, axes] = t
        stats.append(len(new))
        if t % 2 == 0:
            i = t // 2
            if i in checks:
                ranks = set().union(*(h[i] for _, _, h, _ in states.values()))
                forward[i] = len(ranks)
                if signs is not None:
                    signs[i] = len({tuple(v > 0 for v in rank) for rank in ranks})
            for i in set(forward) - set(resolved):
                if len(set().union(*(h[i] for _, _, h, _ in states.values()))) == 1:
                    resolved[i] = t // 2 - i
    return {t: set().union(*(r[t] for _, _, r, _ in states.values()))
            for t in checks}, stats, forward, resolved, sum(n for _, _, _, n in states.values())


def order_pair(first, second):
    slots = [(int(y), int(x), i + 1) for i, (x, y) in enumerate(first)]
    slots.extend((int(y), int(x), -i - 1) for i, (x, y) in enumerate(second))
    return tuple(v for y, x, v in sorted(slots))


def centers(panel):
    """Subtract a complete PSF at the first remaining nonzero pixel."""
    work = panel.astype(np.int32)
    weights = [1, 3, 6, 9, 6, 3, 1]
    stamp = np.outer(weights, weights)
    rows, cols = np.nonzero(work)
    points = []
    for y, x in zip(rows.tolist(), cols.tolist()):
        n = int(work[y, x])
        if n:
            assert n > 0
            points.extend([(x + 3, y + 3)] * n)
            work[y:y + 7, x:x + 7] -= n * stamp
    assert len(points) == 78 and not np.any(work)
    return np.asarray(points, dtype=np.int64)


def read(workspace, trial):
    seeds = np.loadtxt(workspace / f'{trial}_start.csv', dtype=np.int64, skiprows=1, delimiter=',')
    seeds = seeds[np.argsort(seeds[:, 0])]
    assert np.array_equal(seeds[:, 0], np.arange(1, 40))
    initial = seeds[:, 1:].reshape(39, 2, 3).transpose(1, 0, 2).copy()
    checks = np.loadtxt(workspace / f'{trial}_panels.csv', dtype=int, skiprows=1).tolist()
    observed = []
    for page in range(1, 11):
        with Image.open(workspace / f'{trial}{page:02}.png') as image:
            tiles = np.asarray(image).reshape(4, 512, 4, 512)
        for i in range(4):
            for j in range(4):
                observed.append(centers(tiles[i, :, j, :]))
    return initial, observed, checks


def solve(workspace, trial):
    initial, observed, checks = read(workspace, trial)
    # Each axis is observed one or two samples apart. Peak changes lie
    # on a half-integer grid and cannot exceed two panel widths.
    for half_units in range(2045):
        try:
            orders, _, _, _, _ = track(initial, observed, set(checks), half_units)
        except ValueError:
            continue
        break
    else:
        raise ValueError("no admissible assignment")
    assert all(len(orders[t]) == 1 for t in checks)
    return [next(iter(orders[t])) for t in checks]


if __name__ == '__main__':
    root, output = map(Path, sys.argv[1:])
    answer = {key: solve(root, key) for key in 'AB'}
    output.write_text(json.dumps(answer) + '\n', encoding='utf-8')
