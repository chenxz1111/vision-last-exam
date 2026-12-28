"""Recover the instrument wiring and the union of all admissible covers."""
from pathlib import Path
import json
import sys
from itertools import product

import numpy as np
from PIL import Image
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix


def read(path):
    img = np.asarray(Image.open(path)).astype(int)
    h = np.array([1, 2, 3, 4, 5, 4, 3, 2, 1])
    kernel = np.outer(h, h)
    # The horizontal kernel has no zero at a 2048th root of unity.
    K = np.fft.rfft(h, n=2048)
    centers = []
    for y, row in enumerate(img):
        if not row.any():
            continue
        counts = np.rint(np.fft.irfft(np.fft.rfft(row) / K)).astype(int)
        assert set(np.unique(counts)) <= {0, 1}
        for left in np.flatnonzero(counts):
            cols = (np.arange(9) + left) % 2048
            img[y:y+9, cols] -= kernel
            centers.append((y + 4, (left + 4) % 2048))
    assert not img.any() and len(centers) == 854
    y, x = np.array(sorted(centers)).T
    return x, (1024 - y) * (6 / 2048)


def phi(x, s, r):
    return ((s * (x - 32*r)) % 2048 - 1024) * (np.pi / 1024)


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def candidate_wirings(A, B, C):
    x, h = A
    a = phi(x, 1, 0)
    j, g = B
    l, k = C
    settings = np.array(list(product([1, -1], range(64))))
    b = phi(j[None, :], *settings.T[:, :, None])
    c = phi(l[None, :], *settings.T[:, :, None])
    keep = np.ones((128, 128), bool)
    # Every entry must admit a chord and an exit in any complete cover.
    for i in np.argsort((abs(h[:, None] - k) < .06).sum(1)):
        out = np.where(abs(h[i] - k) < .06)[0]
        pairs = np.argwhere(keep)
        for q in np.unique(pairs[:, 1]):
            d = wrap(c[q, out] - a[i])/2
            good = (.01 < abs(d)) & (abs(d) < 1.4)
            m = np.arcsinh(np.sinh((h[i]+k[out])/2) / np.sinc(d/np.pi))
            f, t = np.where((abs(m[:, None] - g) < .03) & good[:, None])
            keep[:, q] &= (abs(wrap(b[:, t] - a[i] - d[f])) < .03).any(1)
        if keep.sum() == 1:
            break
    assert keep.sum() == 1
    return settings[np.argwhere(keep)[0]].tolist()


def triples(A, B, C, w):
    x, h = A
    a = phi(x, 1, 0)
    b, g = phi(B[0], *w[0]), B[1]
    c, k = phi(C[0], *w[1]), C[1]
    i, j = np.where(abs(h[:, None] - k) < .06)
    d = wrap(c[j] - a[i])/2
    m = np.arcsinh(np.sinh((h[i]+k[j])/2) / np.sinc(d/np.pi))
    f, t = np.where((abs(m[:, None] - g) < .03) &
                    ((abs(d) < 1.4) & (abs(d) > .01))[:, None])
    ok = abs(wrap(b[t] - a[i[f]] - d[f])) < .03
    f, t = f[ok], t[ok]
    return np.stack([i[f], t, j[f]], 1), np.sign(-d[f]).astype(int)


def union(e, n):
    rows = (e + n * np.arange(3)).ravel()
    cols = np.repeat(np.arange(len(e)), 3)
    mat = coo_matrix((np.ones(e.size), (rows, cols)), shape=(3*n, len(e))).tocsc()
    seen = np.zeros(len(e), bool)
    while True:
        # A zero optimum rules out all still unseen triples simultaneously.
        result = milp(seen.astype(float) - 1, integrality=np.ones(len(e)),
                      bounds=Bounds(0, 1), constraints=LinearConstraint(mat, 1, 1),
                      options={'mip_rel_gap': 0})
        assert result.success
        used = result.x > .5
        assert (mat @ used == 1).all()
        if result.fun > -.5:
            return seen
        seen |= used


def solve(folder):
    obs = [read(folder / (name + '.png')) for name in ['entry', 'chord', 'exit']]
    w = candidate_wirings(*obs)
    e, sign = triples(*obs, w)
    keep = union(e, len(obs[0][0]))
    v = e[keep] + 1
    v[:, 2] *= sign[keep]
    return dict(chord=w[0], exit=w[1], triples=sorted(v.tolist()))


if __name__ == '__main__':
    Path(sys.argv[2]).write_text(json.dumps(solve(Path(sys.argv[1]))) + '\n')
