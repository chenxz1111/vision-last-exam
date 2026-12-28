"""Certify two alternative histories after hiding exactly one double-exposure panel.

Run from the task root with the two original TRC files in the directory named
on the command line. The recorder samples are retained in both alternatives.
"""
from pathlib import Path
from math import exp, fsum
import argparse
import hashlib
import json

import numpy as np
from PIL import Image

from rebuild import CASES, SOURCE_SHA256, prepare
from verify import inputs, prove

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'environment' / 'assets'

# Each tuple is (sample time, one-based ID, grid axis, integer displacement).
# The first four edits exchange centers at the scored panel. Further edits
# affect only a hidden panel and keep the peak velocity change feasible.
CASES_TO_TEST = {
    'A': (65, [(127, 37, 'X', 2), (127, 37, 'Y', 1), (128, 23, 'Y', -2),
               (128, 23, 'Z', -1), (129, 37, 'X', 1), (130, 23, 'Y', -1)]),
    'B': (110, [(217, 10, 'X', -1), (217, 10, 'Y', -2), (218, 4, 'Y', 1),
                (218, 4, 'Z', 2), (219, 4, 'Z', 1)]),
}


def source(path, start, seed):
    """Recompute the grid using scalar sums and a quaternion rotation."""
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SOURCE_SHA256[path.stem]
    lines = raw.decode('ascii').splitlines()
    hz, camera, n, markers, unit, original, first, total = lines[2].split('\t')[:8]
    assert (hz, camera, markers, unit, original, first) == ('120', '120', '39', 'm', '200', '1')
    assert len(lines) - 5 == int(n) == int(total)
    labels = lines[3].split('\t')[2::3]
    assert len(labels) == len(set(labels)) == 39 and all(labels)
    values = []
    for i, line in enumerate(lines[5:]):
        row = line.split('\t')
        assert int(row[0]) == i + 1 and abs(float(row[1]) - i / 120) < 1e-6
        if start - 9 <= i < start + 322 + 9:
            values.append(list(map(float, row[2:119])))
    assert np.shape(values) == (340, 117) and np.isfinite(values).all()
    rng = np.random.default_rng(seed)
    q = rng.normal(size=4)
    x, y, z, w = q / np.linalg.norm(q)
    rot = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
           [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
           [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    order = rng.permutation(39).tolist()
    kernel = [exp(-k * k / 18) for k in range(-9, 10)]
    total_weight = fsum(kernel)
    grid = np.empty((322, 39, 3))
    for t in range(322):
        for m, o in enumerate(order):
            v = [fsum(values[t + r][3 * o + a] * k for r, k in enumerate(kernel)) / total_weight
                 for a in range(3)]
            for d in range(3):
                grid[t, m, d] = 250 * fsum(v[a] * rot[a][d] for a in range(3))
    grid += 256 - (grid.min((0, 1)) + grid.max((0, 1))) / 2
    # Validate all 37,674 coordinates of this trial, including undrawn axes.
    margin = float(np.min(np.abs(grid % 1 - 0.5)))
    assert margin > 1e-6
    xyz = np.floor(grid + 0.5).astype('int64')
    assert np.array_equal(xyz, prepare(path, start, seed))
    return xyz


def peak_twice(xyz):
    """The omitted panel still has two integer positions for each marker.

    Keep the original sampling schedule, even on the unobserved exposures.
    """
    assert xyz.shape == (322, 39, 3) and xyz.dtype.kind == 'i'
    assert xyz.min() >= 3 and xyz.max() <= 508
    peak = 0
    for axis in range(3):
        ts = [-1, 0] + [t for t in range(1, 321) if axis in ((t - 1) % 3, t % 3)]
        gaps = np.diff(ts)
        assert np.isin(gaps, [1, 2]).all()
        v2 = np.diff(xyz[np.array(ts) + 1, :, axis], axis=0) * (2 // gaps[:, None])
        peak = max(peak, int(np.abs(np.diff(v2, axis=0)).max()))
    return peak


def render(xyz, p):
    frame = np.zeros((512, 512), dtype='int32')
    weights = [1, 3, 6, 9, 6, 3, 1]
    stamp = np.outer(weights, weights)
    points = []
    for t, sign in ((2 * p - 1, 1), (2 * p, -1)):
        for m, row in enumerate(xyz[t + 1], 1):
            x, y = int(row[(t - 1) % 3]), int(row[t % 3])
            assert 3 <= x <= 508 and 3 <= y <= 508
            points.append((y, x, sign * m))
            frame[y - 3:y + 4, x - 3:x + 4] += stamp
    assert len(points) == 78 and frame.sum() == 78 * sum(weights)**2
    assert frame.min() >= 0 and frame.max() < 256
    return frame, sorted(points)


def check(key, raw):
    trial, start, seed = CASES[key]
    xyz = source(raw / (trial + '.trc'), start, seed)
    init, obs, checks = inputs(DATA, key)
    assert np.array_equal(xyz[:2], np.array(init)[:, 1:].reshape(39, 2, 3).transpose(1, 0, 2))
    omit, edits = CASES_TO_TEST[key]
    assert omit not in checks and omit - 1 in checks

    # Reject 1.5 by a necessary condition on an entirely visible prefix.
    # A smaller peak must also pass 1.5, and the attainable grid is half-integral.
    prefix = {'A': 15, 'B': 32}[key]
    assert prefix < omit - 1
    try:
        prove(init, obs[:prefix], 3)
    except ValueError as exc:
        assert str(exc) == 'inconsistent track'
    else:
        raise AssertionError('lower bound not certified')

    alt = xyz.copy()
    for t, m, axis, delta in edits:
        a = 'XYZ'.index(axis)
        assert a in ((t - 1) % 3, t % 3) and (t + 1) // 2 in (omit - 1, omit)
        alt[t + 1, m - 1, a] += delta
    assert peak_twice(xyz) == peak_twice(alt) == 4

    gold = json.loads((ROOT / 'tests/gt.json').read_text())[key]
    different_images, different_orders = [], []
    brightest = [0, 0]
    for p in range(1, 161):
        if (p - 1) % 16 == 0:
            with Image.open(DATA / f'{key}{(p - 1) // 16 + 1:02}.png') as handle:
                assert handle.mode == 'L' and handle.size == (2048, 2048)
                page = np.asarray(handle)
        r, c = divmod((p - 1) % 16, 4)
        target = page[512 * r:512 * (r + 1), 512 * c:512 * (c + 1)]
        original, slots = render(xyz, p)
        other, alternate = render(alt, p)
        assert np.array_equal(original, target)
        brightest = [max(brightest[0], int(original.max())), max(brightest[1], int(other.max()))]
        if not np.array_equal(other, target):
            different_images.append(p)
        if p in checks:
            assert len({(y, x) for y, x, _ in slots}) == 78
            ids = [m for _, _, m in slots]
            new_ids = [m for _, _, m in alternate]
            assert ids == gold[checks.index(p)]
            if ids != new_ids:
                different_orders.append(p)
                changes = [i for i, (a, b) in enumerate(zip(ids, new_ids)) if a != b]
                assert len(changes) == 2
                i, j = changes
                assert ids[i] == new_ids[j] and ids[j] == new_ids[i] and ids[i] * ids[j] < 0
    assert different_images == [omit] and different_orders == [omit - 1]
    return dict(source_panels_identical=160, alternative_panels_identical=159,
                altered_panels=different_images, changed_scored_orders=different_orders,
                max_intensity_source_and_alternative=brightest,
                intact_prefix_excluding_peak_1_5=prefix, peak_both=2,
                edits_time_id_axis_delta=edits)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('run without Python optimization')
    parser = argparse.ArgumentParser()
    parser.add_argument('raw', type=Path, help='directory with HighKnees.trc and JumpingJacks.trc')
    args = parser.parse_args()
    results = {key: check(key, args.raw) for key in 'AB'}
    # Apply each omission separately. The other trial remains intact in each run.
    total = sum(v['source_panels_identical'] for v in results.values())
    for item in results.values():
        assert total == 320
        item['all_panels_unchanged_in_this_omission'] = total - len(item['altered_panels'])
        assert item['all_panels_unchanged_in_this_omission'] == 319
    print(json.dumps(results, indent=2))
