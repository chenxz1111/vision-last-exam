#!/usr/bin/env python3
"""Compare repeated categorical predictions on the same sources in different orders."""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import permutations
import json
import math
import sys

MAX_BYTES = 2 * 1024 * 1024
MAX_LAYOUTS = 512
MAX_SOURCES = 4096
MAX_EXACT = 9


def unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key")
    return result


def tokens(values):
    if not isinstance(values, list) or not 2 <= len(values) <= MAX_SOURCES:
        raise ValueError("invalid array length")
    for value in values:
        if (not isinstance(value, str) or not value or value.strip() != value
                or not value.isprintable()):
            raise ValueError("invalid identifier or categorical label")
    return tuple(values)


def index_wave(records):
    """Index by display order and put predictions in canonical source order."""
    if not isinstance(records, list) or not 2 <= len(records) <= MAX_LAYOUTS:
        raise ValueError("invalid number of layouts")
    rows = {}
    sources = None
    for record in records:
        if not isinstance(record, dict) or set(record) != {"order", "predictions"}:
            raise ValueError("invalid sheet")
        order = tokens(record["order"])
        labels = tokens(record["predictions"])
        if len(order) != len(labels) or len(set(order)) != len(order):
            raise ValueError("expected one label for each distinct source")
        if order in rows:
            raise ValueError("repeated layout within one wave")
        lookup = dict(zip(order, labels))
        if sources is None:
            sources = sorted(order)
        if len(sources) != len(order) or any(key not in lookup for key in sources):
            raise ValueError("source set changed")
        rows[order] = tuple(lookup[key] for key in sources)
    return rows


def mismatch(left, right):
    return sum(x != y for x, y in zip(left, right))


def exact_tail(left, right, same):
    """One-sided reference under exchangeability of whole source-aligned sheets."""
    k = len(left)
    distances = [[mismatch(x, y) for y in right] for x in left]
    # With the grand total fixed, a smaller diagonal means a larger contrast.
    extreme = sum(
        sum(row[j] for row, j in zip(distances, permutation)) <= same
        for permutation in permutations(range(k))
    )
    return {"at_least_observed": extreme, "permutations": math.factorial(k)}


def audit(data):
    if not isinstance(data, dict) or set(data) != {"wave_a", "wave_b"}:
        raise ValueError("expected two waves")
    a, b = (index_wave(data[key]) for key in ("wave_a", "wave_b"))
    if a.keys() != b.keys():
        raise ValueError("waves have different layouts")
    left = list(a.values())
    right = [b[key] for key in a]
    k, n = len(left), len(left[0])
    same = sum(mismatch(x, y) for x, y in zip(left, right))

    # For each source, equal cross-wave predictions contribute count_A * count_B.
    # This counts all k^2 pairs without materializing them on large schedules.
    equal = 0
    for x, y in zip(zip(*left), zip(*right)):
        counts = Counter(x)
        equal += sum(counts[v] for v in y)
    other = k * k * n - equal - same
    same_total = k * n
    other_total = same_total * (k - 1)
    return {
        "sources": n,
        "layouts": k,
        "same_order": {"differences": same, "comparisons": same_total},
        "different_order": {"differences": other, "comparisons": other_total},
        "excess_disagreement": (other - (k - 1) * same) / other_total,
        "permutation_tail": exact_tail(left, right, same) if k <= MAX_EXACT else None,
        "exact_layout_limit": MAX_EXACT,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        raw = sys.stdin.buffer.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError("input too large")
        result = audit(json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object))
    except (OSError, ValueError, RecursionError):
        # Input and exception text may contain private answer data.
        print("Invalid input. See scripts/AUDIT_REORDERED_PREDICTIONS.md.", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
