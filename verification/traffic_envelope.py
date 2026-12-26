"""An independent uniform error envelope from measured angular strokes to VLE answer fields.
Only the primary extractor is called for comparison. No source trajectory, pose or answer
is read before inference. Requires Python 3.9+, NumPy and OpenCV. Run with python3 -B.
"""

import hashlib
import itertools
import json
import math
import runpy
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(sys.argv[1]).resolve()
CENTRE = np.array([448.0, 466.0])
NAMES = "PABC"
cv2.setNumThreads(1)


def blobs(tile, pink=False):
    low, high = (
        ((60, 8, 175), (225, 150, 255)) if pink else ((120, 147, 0), (255, 255, 155))
    )
    _, _, stats, points = cv2.connectedComponentsWithStats(cv2.inRange(tile, low, high))
    return [(s, p - CENTRE) for s, p in zip(stats[1:], points[1:]) if s[4] > 100]


def pixel_read(frame, first):
    tiles = [frame[r : r + 896, c : c + 896] for r in (0, 896) for c in (0, 896)]
    # Foreground pixel means rather than contour moments. The shape area and width
    # discriminate the triangle (smallest area), square and diamond (largest width).
    posts = [-1] * 3
    post_errors = []
    for s, (x, y) in blobs(tiles[0]):
        k = 0 if s[4] < 1800 else (1 if s[2] < 58 else 2)
        assert posts[k] == -1
        u = math.atan2(x, -y) * 12 / math.pi
        posts[k] = round(u) % 24
        post_errors.append(abs(u - round(u)) * 15)
    assert -1 not in posts
    results = []
    for tile in tiles[1:]:
        pink = blobs(tile, True)
        assert len(pink) == int(first)
        row = [math.atan2(x, -y) / 3 for _, (x, y) in pink + blobs(tile)]
        assert 2 <= len(row) <= 4
        results.append(row[: int(first)] + sorted(row[int(first) :]))
    return np.array(posts), np.array(results), max(post_errors)


def decode():
    video = ROOT / "environment/assets/traffic.mp4"
    ref = runpy.run_path(str(ROOT / "solution/solve.py"))["read_tile"]
    cap = cv2.VideoCapture(str(video))
    obs, max_post, max_bearing, min_sep = [], 0.0, 0.0, math.inf
    for f in range(352):
        ret, img = cap.read()
        assert ret
        first = f % 44 < 4
        posts, angles, p_err = pixel_read(img, first)
        ref_posts, ref_angles = ref(img, first)
        ref_angles[:, int(first) :].sort(axis=1)
        if f % 4 == 0:
            obs.append((posts, angles))
        p0, a0 = obs[-1]
        assert np.array_equal(p0, posts) and np.array_equal(p0, ref_posts)
        max_post = max(max_post, p_err)
        max_bearing = max(
            max_bearing, np.max(np.abs(angles - a0)), np.max(np.abs(ref_angles - a0))
        )
        min_sep = min(min_sep, np.diff(np.sort(angles, axis=1), axis=1).min())
    assert not cap.read()[0]
    cap.release()
    return obs, {
        "video_sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
        "frames": 352,
        "methods": 2,
        "nominal": "first frame of hold, connected foreground centroids",
        "max_post_deviation_deg": max_post,
        "max_physical_bearing_difference_deg": np.degrees(max_bearing),
        "min_physical_bearing_separation_deg": np.degrees(min_sep),
        "bearings_per_offset": sum(a.size for _, a in obs),
    }


def grouping(obs, first, delta):
    posts, angles = obs
    n = angles.shape[1]
    phi = posts * np.pi / 12
    sites = 740 * np.column_stack([np.sin(phi), -np.cos(phi)])
    t = angles + phi[:, None]
    normals = np.stack([np.cos(t), np.sin(t)], axis=-1)
    triples = np.array(list(itertools.product(range(n), repeat=3)))
    h = normals[np.arange(3), triples]
    rhs = (h * sites).sum(2)
    pinv = np.linalg.pinv(h)
    x = (pinv @ rhs[..., None])[..., 0]
    e = np.linalg.norm((h * x[:, None, :]).sum(2) - rhs, axis=1)
    s = np.linalg.svd(h, compute_uv=False)[:, -1]
    # All measurement errors are independent and continuous. ||dH|| <= m.
    # For x fitted to H, y, r=Hx-y, H^T r=0. At x, perturbing a row
    # changes its residual by <= delta * distance to the corresponding post.
    m = delta * math.sqrt(3)
    assert min(s) > m + 1e-7
    eta = delta * np.linalg.norm(x[:, None] - sites, axis=(1, 2))
    # (H')^+ r = (H'^T H')^-1 dH^T r; inflate for floating-point slack.
    radius = (eta + m * e / (s - m)) / (s - m) + 1e-7
    upper = e + eta + 1e-7
    lower = np.maximum(0.0, e - eta - m * radius - 1e-7)
    # Identify a full matching by its n smallest residuals. Then EVERY other
    # matching needs at least one outside triplet, even without the pink constraint.
    order = np.argsort(e)
    take, other = order[:n], order[n:]
    assert (np.sort(triples[take], axis=0) == np.arange(n)[:, None]).all()
    gap = min(lower[other]) - np.linalg.norm(upper[take])
    assert gap > 1e-6, gap
    if first:
        pink = take[(triples[take] == 0).all(axis=1)]
        assert len(pink) == 1
        nonpink = take[take != pink[0]]
        take = np.r_[pink, nonpink[x[nonpink, 0].argsort()]]
    return (
        x[take],
        radius[take],
        {
            "gap": gap,
            "max_radius": max(radius[take]),
            "min_s": min(s),
            "selected": n,
            "mixed": n**3 - n,
        },
    )


def options(scene):
    rows = []
    for j, (pos, r, _) in enumerate(scene[1:], 1):
        for k in range(4):
            for perm in itertools.permutations(range(4), len(pos)):
                a = np.zeros((4, 2))
                b = np.zeros(4)
                a[list(perm)] = pos
                b[list(perm)] = r
                rows.append((j, k, perm, a, b))
            pos = pos[:, ::-1] * [-1, 1]
    j, k, p, x, r = zip(*rows)
    return np.array(j), np.array(k), p, np.array(x), np.array(r)


def search(scene, cap, robust=False):
    # Recompute every candidate term. n/v arrays are per identity, never per detection.
    id_, _, perm, X, R = options(scene)
    visible = R > 0
    flags = visible @ np.array([1, 2, 4, 8])
    leaves = []
    seen = pruned = 0
    min_prune_gap = math.inf

    def visit(used, path, prev, last, rad, vold, berr, energy):
        nonlocal cap, seen, pruned, min_prune_gap
        if used == 2047:
            leaves.append((energy, path))
            if not robust:
                cap = energy
            return
        ids = np.flatnonzero(
            (((1 << id_) & used) == 0)
            & ((prev | flags) == 15)
            & ((len(path) != 9) | (flags == 15))
        )
        seen += len(ids)
        if not len(ids):
            return
        d = 2 - ((prev >> np.arange(4)) & 1)
        vnew = (X[ids] - last) / d[:, None]
        eps = (R[ids] + rad) / d if robust else np.zeros((len(ids), 4))
        speed = np.maximum(0.0, np.linalg.norm(vnew, axis=2) - eps)
        acc = np.maximum(0.0, np.linalg.norm(vnew - vold, axis=2) - eps - berr)
        cost = energy + (
            (speed**2 * d + 16 * np.nan_to_num(acc) ** 2) * visible[ids]
        ).sum(1)
        keep = np.flatnonzero(cost <= cap + 1e-5)
        pruned += len(ids) - len(keep)
        if robust and len(keep) < len(ids):
            min_prune_gap = min(
                min_prune_gap, float(cost[cost > cap + 1e-5].min() - cap)
            )
        for ix in keep[cost[keep].argsort()]:
            if cost[ix] > cap + 1e-5:
                break
            h = ids[ix]
            ok = visible[h]
            visit(
                used | (1 << id_[h]),
                path + (h,),
                flags[h],
                np.where(ok[:, None], X[h], last),
                np.where(ok, R[h], rad),
                np.where(ok[:, None], vnew[ix], vold),
                np.where(ok, eps[ix], berr),
                cost[ix],
            )

    visit(1, (), 15, *scene[0][:2], np.full((4, 2), np.nan), np.zeros(4), 0.0)
    if robust:
        return leaves, seen, pruned, min_prune_gap
    if not leaves:
        return None
    energy, path = min(leaves)
    order = [0] + [id_[h] for h in path]
    exit_ids = np.array(perm[path[-1]])[np.argsort(scene[order[-1]][0][:, 0])]
    trajectory = np.array([scene[0][0]] + [X[h] for h in path])
    radius = np.array([scene[0][1]] + [R[h] for h in path])
    return energy, path, order, exit_ids, trajectory, radius


def quadratic(scene, path, opts):
    # A motion cost is a sum of squared linear forms on the SAME measured
    # coordinates, re-ordered and quarter-turned per hypothesis. Its linear
    # variation thus cancels for subtracks shared by two hypotheses.
    ids, turn, perm, X, R = opts
    x = np.array([scene[0][0]] + [X[h] for h in path])
    r = np.array([scene[0][1]] + [R[h] for h in path])
    g = np.zeros_like(x)
    nominal = quad_upper = 0.0
    for a in range(4):
        ts = np.flatnonzero(r[:, a])
        d = np.diff(ts)
        v = np.diff(np.eye(len(ts)), axis=0) / d[:, None]
        matrix = np.vstack([v * np.sqrt(d)[:, None], 4 * np.diff(v, axis=0)])
        residual = matrix @ x[ts, a]
        g[ts, a] = 2 * (matrix.T @ residual)
        nominal += np.sum(residual**2)
        quad_upper += np.sum((abs(matrix) @ r[ts, a]) ** 2)
    grad = [None] * 11
    grad[0] = g[0]
    for t, h in enumerate(path, 1):
        local = g[t, list(perm[h])]
        for _ in range(turn[h]):
            local = local[:, ::-1] * [1, -1]
        grad[ids[h]] = local
    return nominal, quad_upper, np.vstack(grad)


def evaluate(scene):
    cap = 16000.0
    solution = None
    while solution is None:
        cap *= 2
        solution = search(scene, cap)
        assert cap <= 2**21
    best, path, order, exit_ids, X, R = solution
    upper = 0.0
    gaps = []
    outages = []
    for a in range(4):
        ts = np.flatnonzero(R[:, a])
        d = np.diff(ts)
        v = np.diff(X[ts, a], axis=0) / d[:, None]
        b = (R[ts[1:], a] + R[ts[:-1], a]) / d
        upper += np.sum(d * (np.linalg.norm(v, axis=1) + b) ** 2) + 16 * np.sum(
            (np.linalg.norm(np.diff(v, axis=0), axis=1) + b[1:] + b[:-1]) ** 2
        )
        for i in np.flatnonzero(d > 1):
            outages.append((np.linalg.norm(v[i]) * 2, b[i] * 2, a))
    leaves, nodes, pruned, prune_gap = search(scene, upper, True)
    assert sum(p == path for _, p in leaves) == 1
    opts = options(scene)
    e0, q0, g0 = quadratic(scene, path, opts)
    assert abs(e0 - best) < 1e-5
    rem = []
    for _, other in leaves:
        if other == path:
            continue
        e, _, g = quadratic(scene, other, opts)
        bound = (
            e
            - e0
            - q0
            - np.dot(
                np.concatenate([r for _, r, _ in scene]), np.linalg.norm(g - g0, axis=1)
            )
        )
        assert bound > 1e-5, (best, e, len(leaves), bound)
        rem.append(bound)

    def margin(seq, key):
        seq.sort()
        d, b, k = seq[0]
        gap = min(z - r for z, r, y in seq if key(y) != key(k)) - d - b
        assert gap > 1e-5, gap
        gaps.append(gap)
        return k

    entry = scene[0][0][1:, 0]
    exitx, exitr = scene[order[-1]][:2]
    ix = exitx[:, 0].argsort()
    for pos, r in ((entry, scene[0][1][1:]), (exitx[ix, 0], exitr[ix])):
        gaps.append(min(np.diff(pos) - r[1:] - r[:-1]))
        assert gaps[-1] > 1e-6
    distances = [
        (np.linalg.norm(X[t, 0] - X[u, a]), R[t, 0] + R[u, a], (t, u, a))
        for t in range(11)
        for u in range(11)
        for a in range(1, 4)
        if R[t, 0] and R[u, a]
    ]
    t, u, a = margin(distances, lambda z: z[2])
    assert t != u
    margin(distances, lambda z: (z[0] < z[1], z[0] > z[1]))
    _, _, enc = margin([v for v in distances if v[2][0] == v[2][1]], lambda z: z[2])
    far = margin([(-d, b, j) for d, b, j in outages], lambda z: z)
    fields = [
        "-".join(f"{i + 1:02d}" for i in order),
        NAMES[a],
        NAMES[enc],
        ("P" if t < u else NAMES[a]),
        "".join(NAMES[i] for i in exit_ids),
        NAMES[far],
    ]
    return fields, {
        "nominal_energy": best,
        "upper_energy": upper,
        "checked_extensions": nodes,
        "rejected_by_prefix_bound": pruned,
        "min_prune_cost_gap": prune_gap,
        "prefix_survivors": len(leaves),
        "certified_winners": 1,
        "min_extra_leaf_cost_margin": min(rem, default=None),
        "remaining_gaps": dict(
            zip(
                [
                    "start_x",
                    "exit_x",
                    "path",
                    "precedence",
                    "encounter",
                    "reacquisition",
                ],
                gaps,
            )
        ),
    }


def main():
    frames, info = decode()
    print(info, flush=True)
    delta = float(sys.argv[2]) if len(sys.argv) > 2 else 0.02
    assert info["max_physical_bearing_difference_deg"] <= delta
    info["distance_to_physical_angle_wrap_deg"] = 60 - max(
        np.degrees(np.max(abs(b))) for _, b in frames
    )
    assert (
        info["distance_to_physical_angle_wrap_deg"] > delta
        and info["max_post_deviation_deg"] < 7.5
    )
    assert info["min_physical_bearing_separation_deg"] > 2 * delta
    results = [
        grouping(f, i % 11 == 0, math.radians(delta)) for i, f in enumerate(frames)
    ]
    solutions, stats = {}, {}
    for i in range(8):
        key = f"S{i + 1:02d}"
        solutions[key], stats[key] = evaluate(results[11 * i : 11 * i + 11])
        print(key, stats[key], flush=True)
    # Only now access the official key.
    assert solutions == json.loads((ROOT / "tests/gt.json").read_text())
    record = {
        "decode": info,
        "angular_bound_deg": delta,
        "selected": sum(d["selected"] for _, _, d in results),
        "mixed": sum(d["mixed"] for _, _, d in results),
        "min_group_gap": min(d["gap"] for _, _, d in results),
        "max_position_radius": max(d["max_radius"] for _, _, d in results),
        "min_triplet_singular": min(d["min_s"] for _, _, d in results),
        "scenes": stats,
        "matched_fields": 48,
        "versions": {"opencv": cv2.__version__, "numpy": np.__version__},
    }
    Path("traffic_envelope.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
