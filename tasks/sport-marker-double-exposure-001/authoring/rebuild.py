"""Recreate the two displays and their answers from original OptiTrack trial files."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'solution'))
from solve import track  # noqa: E402

CASES = {'A': ('HighKnees', 1931, 13441), 'B': ('JumpingJacks', 4171, 29121)}
SOURCE_SHA256 = {
    'HighKnees': '9916b11f4e6df43f735896fdd1ee357d16367f52778247feb104a4d4c7a691aa',
    'JumpingJacks': 'f03f5d034a949dac40657ad95b893e72f2f4bf26a8160e2fa02606287057b066',
}
R = [1, 3, 6, 9, 6, 3, 1]
STAMP = np.outer(R, R)


def prepare(trial, start, seed):
    data = np.loadtxt(trial, skiprows=5, usecols=range(2, 119)).reshape(-1, 39, 3)
    rng = np.random.default_rng(seed)
    rotation = Rotation.random(random_state=rng).as_matrix()
    perm = rng.permutation(39)
    filtered = gaussian_filter1d(1000 * data, 3, axis=0, radius=9)
    # Every retained row lies inside the source data with a complete temporal kernel.
    assert 9 <= start and start + 322 + 9 <= len(data)
    xyz = filtered[start:start + 322, perm] @ rotation
    offset = (xyz.min((0, 1)) + xyz.max((0, 1))) / 2
    pixels = np.rint(256 + (xyz - offset) / 4).astype(np.int64)
    assert pixels.min() >= 3 and pixels.max() <= 508
    return pixels


def views(xyz):
    return [row[:, [(t - 1) % 3, t % 3]] for t, row in enumerate(xyz[2:], 1)]


def identity(points):
    # Rows 0..38 are from the first exposure, 39..77 from the second.
    signs = np.r_[1:40, -1:-40:-1]
    order = np.lexsort((points[:, 0], points[:, 1]))
    return signs[order].tolist()


def verify_bound(xyz):
    peak = 0.0
    for x in range(3):
        times = np.array([-1, 0] + [i for i in range(1, 321) if x in ((i - 1) % 3, i % 3)])
        velocities = np.diff(xyz[times + 1, :, x], axis=0) / np.diff(times)[:, None]
        peak = max(peak, np.abs(np.diff(velocities, axis=0)).max())
    assert peak == 2.0


def build(archive, out):
    out.mkdir(parents=True, exist_ok=False)
    if (out.parent / 'derived.json').exists():
        raise FileExistsError(out.parent / 'derived.json')
    answers = {}
    for key, (name, start, seed) in CASES.items():
        trial = archive / (name + '.trc')
        assert hashlib.sha256(trial.read_bytes()).hexdigest() == SOURCE_SHA256[name]
        xyz = prepare(trial, start, seed)
        with (out / f'{key}_start.csv').open('w', newline='') as handle:
            writer = csv.writer(handle, lineterminator='\n')
            writer.writerow(['id', 'x_minus1', 'y_minus1',
                            'z_minus1', 'x_zero', 'y_zero', 'z_zero'])
            for i in range(39):
                writer.writerow([i + 1, *xyz[0, i], *xyz[1, i]])
        verify_bound(xyz)
        exposures = views(xyz)
        observed = [np.vstack(exposures[i:i + 2]) for i in range(0, 320, 2)]
        for page in range(10):
            image = np.zeros((2048, 2048), np.int16)
            for j, points in enumerate(observed[16 * page:16 * (page + 1)]):
                row, col = divmod(j, 4)
                for x, y in points:
                    h, w = 512 * row + y, 512 * col + x
                    image[h - 3:h + 4, w - 3:w + 4] += STAMP
            assert image.max() < 256
            Image.fromarray(image.astype('uint8')).save(out / f'{key}{page + 1:02}.png')
        # Strip archive identities before selection. Labels come from source column order.
        pool = [np.array(sorted(map(tuple, points))) for points in observed]
        checks = [i for i, pts in enumerate(pool, 1) if len(set(map(tuple, pts))) == 78]
        try:
            track(xyz[:2], pool, set(), 3)
        except ValueError:
            pass
        else:
            raise RuntimeError('lower peak is feasible')
        orders, counts, forward, _, paths = track(xyz[:2], pool, set(checks), 4)
        chosen = [i for i in checks if len(orders[i]) == 1 and forward[i] > 1]
        with (out / f'{key}_panels.csv').open('w') as handle:
            handle.write('panel\n')
            for i in chosen:
                handle.write(str(i) + '\n')
        answers[key] = [identity(observed[i - 1]) for i in chosen]
        assert all(orders[i] == {tuple(row)} for i, row in zip(chosen, answers[key]))
        print(key, hashlib.sha256(trial.read_bytes()).hexdigest(), len(chosen), max(counts), paths)
    (out.parent / 'derived.json').write_text(json.dumps(answers) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('raw', type=Path, help='contains HighKnees.trc and JumpingJacks.trc')
    parser.add_argument('output', type=Path, help='new assets folder')
    args = parser.parse_args()
    build(args.raw, args.output)
