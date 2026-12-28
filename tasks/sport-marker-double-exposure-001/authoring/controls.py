"""Compare instant assignments with the complete constrained reconstruction."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'solution'))
from solve import read, track, order_pair  # noqa: E402


def greedy(initial, panels, checks, velocity):
    last = initial[1].astype(float).copy()
    prev = initial[0].astype(float).copy()
    now = np.zeros(3)
    then = -np.ones(3)
    result = []
    for p, points in enumerate(panels, 1):
        targets = []
        times = [2 * p - 1, 2 * p]
        for t in times:
            axes = [(t - 1) % 3, t % 3]
            v = (last - prev) / (now - then)
            guess = last + v * (t - now) if velocity else last
            targets.append(guess[:, axes])
        diff = np.vstack(targets)[:, None, :] - points[None, :, :]
        assignment = linear_sum_assignment(np.square(diff).sum(axis=2))[1]
        pair = points[assignment].reshape(2, 39, 2)
        for t, seen in zip(times, pair):
            axes = [(t - 1) % 3, t % 3]
            prev[:, axes] = last[:, axes]
            last[:, axes] = seen
            then[axes] = now[axes]
            now[axes] = t
        if p in checks:
            result.append(order_pair(*pair))
    return result


def score(pred, truth):
    eq = np.equal(pred, truth)
    return {'panels': int(eq.all(axis=1).sum()), 'signed_ids': int(eq.sum()),
            'exposure_signs': int((np.sign(pred) == np.sign(truth)).sum())}


def check(initial, panels, checks, truth):
    out = {}
    fixed = list(range(1, 40)) + list(range(-1, -40, -1))
    out['fixed'] = score([fixed] * len(checks), truth)
    for velocity in (False, True):
        name = 'joint_greedy_velocity' if velocity else 'joint_greedy_positions'
        out[name] = score(greedy(initial, panels, set(checks), velocity), truth)
    try:
        track(initial, panels, set(), 3)
    except ValueError as error:
        (out['infeasible_at_1.5_from_sample'],) = error.args
    else:
        raise RuntimeError('a smaller maximum is feasible')
    distinct = [p for p, points in enumerate(panels, 1) if len(set(map(tuple, points))) == 78]
    signs = {}
    orders, states, forward, resolved, histories = track(initial, panels, set(distinct), 4, signs)
    chosen = [p for p in distinct if len(orders[p]) == 1 and forward[p] > 1]
    assert chosen == checks
    out['full'] = score([next(iter(orders[i])) for i in chosen], truth)
    out['distinct_panels'] = len(distinct)
    out['indeterminate_distinct_panels'] = sum(len(orders[i]) > 1 for i in distinct)
    out['feasible_histories'] = histories
    out['max_live_states'] = max(states)
    out['max_prefix_orders'] = max(forward[i] for i in chosen)
    out['max_panels_of_lookahead'] = max(resolved[i] for i in chosen)
    out['ambiguous_exposure_signs_by_prefix'] = [p for p in chosen if signs[p] > 1]
    out['overlapping_pairs'] = sum(int(np.triu(
        np.abs(points[:, None, :] - points[None, :, :]).max(axis=2) <= 6, k=1).sum())
        for points in panels)
    return out


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    gold = json.loads((root / 'tests/gt.json').read_text())
    print(json.dumps({key: check(*read(root / 'environment/assets', key), gold[key])
                      for key in 'AB'}, indent=2))
