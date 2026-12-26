"""Pixel and exact algebra cross-checks for art-textile-register-001.
Reuses the saved independent search witnesses and does not claim a fresh search.
No ground truth or authoring acquisition records used for reconstruction.
"""

import csv
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from PIL import __version__ as PIL_VERSION

import sys

TASK = Path(sys.argv[1]).resolve()
INPUT = TASK / "environment/assets"
AUDIT = Path(sys.argv[2]).resolve()
RADII = (0, 1, 2, 4, 7, 13, 22)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(path):
    # Compare EVERY legal centered square. Different decoder + summation paths.
    channel = cv2.imread(str(path), cv2.IMREAD_COLOR)[:, :, 1]
    with Image.open(path) as im:
        green = np.asarray(im)[:, :, 1]
    assert np.array_equal(channel, green)
    height, width = green.shape
    sums = np.zeros((height + 1, width + 1), np.int64)
    sums[1:, 1:] = green.cumsum(axis=0, dtype=np.int64).cumsum(axis=1)
    stats = {}

    def rect(i, j):
        return sums[22 + i : height - 22 + i : 2, 22 + j : width - 22 + j : 2]

    for r in RADII:
        area = (2 * r + 1) ** 2
        total = rect(1 + r, 1 + r) + rect(-r, -r) - rect(-r, 1 + r) - rect(1 + r, -r)
        filt = cv2.boxFilter(channel, cv2.CV_32S, (2 * r + 1,) * 2, normalize=False)[
            22 : height - 22 : 2, 22 : width - 22 : 2
        ]
        assert np.array_equal(total, filt)
        # Exact half-integer gap = |2*(sum mod area)-area| / (2*area).
        num = abs(2 * (total % area) - area)
        assert num.min() >= 1
        rounded = (total + area // 2) // area
        assert np.array_equal(
            np.rint(total.astype("float32") / np.float32(area)), rounded
        )
        stats[r] = {
            "min_half_gap": str(Fraction(int(num.min()), 2 * area)),
            "cases_at_min": int((num == num.min()).sum()),
            "max_sum": int(total.max()),
        }
    return channel, {
        "eligible_centres": total.size,
        "means": total.size * len(RADII),
        "green_sha256": hashlib.sha256(channel.tobytes()).hexdigest(),
        "radii": stats,
    }


def features(r, c):
    return (
        [1]
        + [int(c > k) for k in range(5)]
        + [int(r > k) for k in range(5)]
        + [(r + c) % 2]
    )


def exact_solve(rows):
    # columns = origin, 5 horizontal steps, 5 vertical steps, head offset.
    A = [list(map(Fraction, row)) for row in rows]
    det = Fraction(1)
    for k in range(12):
        j = next(i for i in range(k, len(A)) if A[i][k])
        A[k], A[j] = A[j], A[k]
        pivot = A[k][k]
        det *= pivot
        A[k] = [x / pivot for x in A[k]]
        for j in range(len(A)):
            if j != k:
                v = A[j][k]
                A[j] = [x - v * y for x, y in zip(A[j], A[k])]
    assert not any(any(row) for row in A[12:])
    assert all(x.denominator == 1 for row in A[:12] for x in row[-2:])
    return np.array([[int(x) for x in row[-2:]] for row in A[:12]]), abs(int(det))


def main():
    audit = json.loads(AUDIT.read_text())
    for name, digest in audit["hashes"].items():
        assert sha(INPUT / name) == digest
    assert len(audit["hashes"]) == 6
    assert sha(TASK / "instruction.md") == "9373a7544d40148bd44ca6bfe7a3e7ae711a7b67b0763f10daeee8fe9996b41f"
    result = {
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "pillow": PIL_VERSION,
        "source_audit_sha256": sha(AUDIT),
        "source_audit_opencv": audit["opencv"],
        "assets_matched": 6,
        "instruction_sha256": sha(TASK / "instruction.md"),
        "images": {},
        "matrix": {},
        "endpoints": {},
    }
    images = {}
    for p in "ABC":
        images[p], result["images"][p] = measure(INPUT / (p + ".jpg"))
    with (INPUT / "readings.csv").open() as stream:
        readings = {
            (s, int(i)): np.array(list(map(int, q)))
            for s, i, *q in list(csv.reader(stream))[1:]
        }
    targets = {}
    masks = {}
    with (INPUT / "targets.csv").open() as stream:
        for s, i, r, c in list(csv.reader(stream))[1:]:
            targets[s, int(i)] = (int(r), int(c))
    with (INPUT / "footprint.csv").open() as stream:
        for s, r, c in list(csv.reader(stream))[1:]:
            masks.setdefault(s, set()).add((int(r), int(c)))
    models = {}
    edge_hits = near_fail = 0
    records = sorted(masks)
    for key in records:
        # The saved STN search supplies matching, plate and optical coordinates.
        # No authoring parameters enter the systems of linear equations.
        [a] = [s for p in "ABC" for s in audit["search"][p][key]["solutions"]]
        basis = np.array(a["basis"])
        assert np.array_equal(basis @ basis.T, np.eye(2))
        ch = images[a["plate"]]
        assert (
            set(map(tuple, a["sample_sites"])) == masks[key] and len(masks[key]) == 18
        )
        fault, fr, fc = a["fault"]
        assert a["sample_sites"][fault - 1] == [fr, fc]
        rows = []
        for i, (r, c) in enumerate(a["sample_sites"], 1):
            x, y = np.array(a["T"][r][c]) + ((r + c) % 2) * (a["H"] @ basis)
            assert (
                22 <= x < ch.shape[1] - 22
                and 22 <= y < ch.shape[0] - 22
                and x % 2 == y % 2 == 0
            )
            means = [
                round(
                    Fraction(
                        int(ch[y - k : y + k + 1, x - k : x + k + 1].sum()),
                        (2 * k + 1) ** 2,
                    )
                )
                for k in RADII
            ]
            residual = abs(readings[key, i] + np.diff(means))
            limit = np.array([2, 2, 2, 1, 1, 1])
            if i == fault:
                assert (residual > limit).any()
                near_fail += 1
                continue
            assert (residual <= limit).all()
            edge_hits += int((residual == limit).sum())
            rows.append(features(r, c) + [int(x), int(y)])
        fit, det = exact_solve(rows)
        assert det > 0 and len(rows) == 17
        result["matrix"][key] = {"rank": 12, "nonzero_minor_abs": det}
        local = fit @ basis.T
        assert (local % 2 == 0).all()
        models[key] = (a, local, basis)
    result["genuine_channels_at_inclusive_limit"] = edge_hits
    result["faults_rejected_at_intended_site"] = near_fail
    heads = {tuple(f[-1]) for _, f, _ in models.values()}
    assert len(heads) == 1 and max(abs(v) for v in next(iter(heads))) <= 4
    nominal = np.array([[56, 0]] * 5 + [[0, 56]] * 5)
    z = np.stack([fit[1:11] - nominal for _, fit, _ in models.values()])
    cal = np.zeros((10, 2), dtype=int)
    for j in range(10):
        for k in range(2):
            vals = z[:, j, k]
            [value] = [t for t in range(-4, 5, 2) if (abs(vals - t) <= 8).all()]
            cal[j, k] = value
            lo = [s for s, v in zip(records, vals) if v - value == -8]
            hi = [s for s, v in zip(records, vals) if v - value == 8]
            assert lo and hi
            result["endpoints"][("CR"[j // 5] + str(j % 5) + "uv"[k])] = {
                "at_minus_8": lo,
                "at_plus_8": hi,
            }
    answer = {"calibration": cal.ravel().tolist() + list(map(int, next(iter(heads))))}
    for s, (a, f, basis) in models.items():
        Q = np.array([[features(r, c) for c in range(6)] for r in range(6)]) @ f @ basis
        ideal = f.copy()
        ideal[1:11] -= cal
        ideal[-1] = 0
        P = (
            np.array([[features(r, c) for c in range(6)] for r in range(6)])
            @ ideal
            @ basis
        )
        for grid in (P, Q):
            assert (
                (grid % 2 == 0).all()
                and (grid >= 22).all()
                and (grid < np.array(a["shape"]) - 22).all()
            )
        i, r, c = a["fault"]
        answer[s] = (
            [a["plate"], i, r, c]
            + P[r, c].tolist()
            + [v for k in (1, 2, 3) for v in P[targets[s, k]].tolist()]
        )
    assert answer == json.loads((TASK / "tests/gt.json").read_text())
    result["matched_fields"] = sum(len(v) for v in answer.values())
    result["eligible_centres"] = sum(
        x["eligible_centres"] for x in result["images"].values()
    )
    result["means"] = sum(x["means"] for x in result["images"].values())
    print(
        result["eligible_centres"],
        result["means"],
        result["matched_fields"],
        edge_hits,
        near_fail,
    )
    Path("textile_rounding.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
