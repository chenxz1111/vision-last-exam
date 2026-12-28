"""Non-adaptive threshold cost of recovering an order or passing a box gate."""

from bisect import bisect_left
from collections import Counter
from math import factorial

from .scoring import _format, _inputs


def analyze(payload: dict) -> dict:
    """Compute the exact optimum under the model in docs/thresholds.md."""
    original, intervals, places = _inputs(payload)
    values = sorted(intervals)
    n = len(original)
    # A pair i < j with incompatible answers requires a cut in [i, j).
    # Visit those gap ranges by increasing right endpoint, keeping a packing
    # of disjoint ranges and a hitting set of the same size.
    cuts, lower = [], []
    start = 0
    for j, v in enumerate(values):
        for i in range(start, j):
            w = values[i]
            if intervals[w][1] < intervals[v][0]:
                lower.append([_format(w, places), _format(v, places)])
                cuts.append(j - 1)
                start = j
                break

    groups = []
    counts = Counter(original)
    transcripts = factorial(n)
    left = 0
    for right in cuts + [len(values) - 1]:
        group = values[left:right + 1]
        lo = max(intervals[x][0] for x in group)
        hi = min(intervals[x][1] for x in group)
        if lo > hi:
            raise ArithmeticError("missing constraint within a threshold cell")
        size = sum(counts[x] for x in group)
        transcripts //= factorial(size)
        groups.append({
            "values": [_format(x, places) for x in group],
            "multiplicity": size,
            "intersection": [_format(x, places) for x in (lo, hi)],
            "answer": _format(5 * (lo + hi), places + 1),
        })
        left = right + 1

    return {
        "positions": n,
        "exact_queries": (n - 1) * (len(values) - 1),
        "pass_queries": (n - 1) * len(cuts),
        "thresholds_le": [_format(values[i], places) for i in cuts],
        "lower_bound_disjoint_spans": lower,
        "groups": groups,
        "transcripts": transcripts,
    }


def read(plan: dict, order) -> tuple[int, ...]:
    """Simulate only the prescribed yes/no readings on the first n-1 slots.

    Values are exact decimal strings from the reported support. Bin indices
    are a lossless encoding of the nested binary comparisons at one slot.
    """
    if len(order) != plan["positions"]:
        raise ValueError("unexpected order length")
    from decimal import Decimal
    cuts = list(map(Decimal, plan["thresholds_le"]))
    return tuple(bisect_left(cuts, Decimal(x)) for x in order[:-1])


def predict(plan: dict, transcript) -> list[str]:
    """Produce a prediction from the known design and measurements alone."""
    remaining = [g["multiplicity"] for g in plan["groups"]]
    if len(transcript) != plan["positions"] - 1:
        raise ValueError("wrong number of measured slots")
    for i in transcript:
        if type(i) is not int or i < 0 or i >= len(remaining) or not remaining[i]:
            raise ValueError("inconsistent readings")
        remaining[i] -= 1
    cells = [*transcript, remaining.index(1)]
    return [plan["groups"][i]["answer"] for i in cells]
