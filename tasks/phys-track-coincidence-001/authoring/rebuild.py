"""Recreate calibrated displays and verify the original CMS track correspondences."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import zlib

import numpy as np
from PIL import Image

PREFIX = 915187
DIGEST = 'ad963ac09c2163f66a3405b451bff7cfffb3948f1ffd7e792a15a74add19e6bf'
W = 2048


def events(path):
    # Read only the ZIP header and the 14 complete members used by the task.
    with path.open('rb') as stream:
        data = stream.read(PREFIX)
    assert hashlib.sha256(data).hexdigest() == DIGEST
    pos = 0
    for index in range(15):
        h = struct.unpack_from('<I5H3I2H', data, pos)
        assert h[0] == 0x04034b50 and h[3] == 8
        name = data[pos+30:pos+30+h[-2]]
        pos += 30 + h[-2] + h[-1]
        raw = zlib.decompress(data[pos:pos+h[7]], -15)
        pos += h[7]
        assert len(raw) == h[8] and zlib.crc32(raw) == h[6]
        if index:
            assert name.startswith(b'Events/Run_160578/Event_')
            yield json.loads(raw)
    assert pos == PREFIX


def angles(vec):
    x, y, z = vec
    return np.arctan2(y, x), np.arcsinh(z / np.hypot(x, y))


def recover(source):
    data = []
    for event in events(source):
        group = event['Collections']
        tracks, extras = group['Tracks_V3'], group['Extras_V1']
        for (_, i), (_, j) in event['Associations']['TrackExtras_V1']:
            p, a, q, c = np.asarray(extras[j])
            data.append([*angles(a), *angles(q-p), *angles(c), tracks[i][5]])
    t = np.asarray(data)
    x = np.rint(t[:, :6:2] * W/(2*np.pi) + W/2).astype(int) % W
    y = np.rint(W/2 - t[:, 1:6:2] * W/6).astype(int)
    a, b, c = ((x - W/2) * (2*np.pi/W)).T
    h, g, k = ((W/2-y) * (6/W)).T
    d = ((c-a+np.pi) % (2*np.pi) - np.pi)/2
    mid = np.arcsinh(np.sinh((h+k)/2)/np.sinc(d/np.pi))
    take = ((abs(d) > .01) & (abs(d) < 1.4) & (np.sign(-d) == t[:, 6]) &
            (abs((b-a-d+np.pi) % (2*np.pi) - np.pi) < .03) &
            (abs(h-k) < .06) & (abs(g-mid) < .03) &
            (np.maximum.reduce([abs(h),abs(g),abs(k)]) < 2.96))
    obs = np.stack([x[take], y[take]], axis=-1)
    valid = np.ones(len(obs), bool)
    for column in obs.transpose(1, 0, 2):
        first = np.unique(column, axis=0, return_index=True)[1]
        valid &= np.isin(np.arange(len(obs)), first)
    print('archived, accepted, distinct', len(data), len(obs), valid.sum())
    return obs[valid], t[take, 6][valid].astype(int)


def render(source, output):
    z, signs = recover(source)
    rows = []
    output.mkdir(exist_ok=False)
    for channel, lab, s, r in ((0, 'entry', 1, 0), (1, 'chord', -1, 19), (2, 'exit', 1, 53)):
        x, y = z[:, channel].T
        x = (s*x + 32*r) % W
        rows.append(np.argsort(np.lexsort((x, y))) + 1)
        hist = np.zeros((W, W), dtype=int)
        hist[y, x] = 1
        # Two length-five boxes along each axis give the triangular spot.
        for axis in range(2):
            for _ in range(2):
                hist = sum(np.roll(hist, shift, axis) for shift in range(-2, 3))
        assert hist.max() < 256 and min(y) >= 4 and max(y) < W-4
        Image.fromarray(hist.astype(np.uint8)).save(output/(lab+'.png'))
    return sorted(zip(rows[0], rows[1], rows[2]*signs))


if __name__ == '__main__':
    baseline = render(Path(sys.argv[1]), Path(sys.argv[2]))
    key = json.loads((Path(__file__).resolve().parents[1]/'tests/gt.json').read_text())
    assert len(baseline) == 854 and set(baseline) <= set(map(tuple, key['triples']))
    print('All 854 recorded track triples are in the output union.')
