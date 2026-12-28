"""Exact counterfactual separation for permutations of closed numeric intervals."""

from collections import Counter
from math import factorial
import re


class LimitExceeded(ValueError):
    """An exact search exceeded its budget. No inference about feasibility."""


_MAX_ORDERS = 720
_MAX_STATES = 50_000


def _number(x):
    if type(x) is int and abs(x) < 10**64:
        return x, 0
    if type(x) is str and len(x) <= 66 and re.fullmatch(r"[+-]?[0-9]+(?:\.[0-9]+)?", x):
        whole, _, part = x.partition(".")
        if len(whole.lstrip("+-")) + len(part) <= 64:
            return int(whole + part), len(part)
    raise ValueError("expected an integer or fixed-point decimal string (64 digits at most)")


def _format(x, places):
    if not places:
        return str(x)
    digits = str(abs(x)).zfill(places + 1)
    whole, part = digits[:-places], digits[-places:].rstrip("0")
    return ("-" if x < 0 else "") + whole + ("." + part if part else "")


def _inputs(payload):
    if type(payload) is not dict or set(payload) != {"values", "radii"}:
        raise ValueError("scoring requires exactly values and radii")
    x, r = payload["values"], payload["radii"]
    if not (type(x) is list and type(r) is list and 1 <= len(x) == len(r) <= 10):
        raise ValueError("values and radii must be equal-length arrays of 1 to 10 numbers")
    raw = [_number(a) for a in x + r]
    places = max(d for _, d in raw)
    scaled = [a * 10 ** (places - d) for a, d in raw]
    original = tuple(scaled[:len(x)])
    radii = {}
    for v, radius in zip(original, scaled[len(x):]):
        if radius < 0:
            raise ValueError("radii must be nonnegative")
        if radii.setdefault(v, radius) != radius:
            raise ValueError("equal values must have the same radius")
    return original, {v: (v - r, v + r) for v, r in radii.items()}, places


def _orders(original):
    counts = Counter(original)
    total = factorial(len(original))
    for n in counts.values():
        total //= factorial(n)
    if total > _MAX_ORDERS:
        raise LimitExceeded("more than 720 distinct value orders")
    keys = sorted(counts)

    def visit(prefix):
        if len(prefix) == len(original):
            yield prefix
        for v in keys:
            if counts[v]:
                counts[v] -= 1
                yield from visit(prefix + (v,))
                counts[v] += 1

    return list(visit(()))


def _members(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def _largest_common(original, intervals, columns, all_ids):
    # By symmetry an optimum can always include the input order. Each column
    # can be moved to the largest left endpoint within its common interval.
    profiles = []
    for v, column in zip(original, columns):
        lo, hi = intervals[v]
        sets = {
            sum(column[w] for w, (l, h) in intervals.items() if l <= point <= h)
            for point, _ in intervals.values() if lo <= point <= hi
        }
        maximal = [a for a in sets if not any(a != b and a & b == a for b in sets)]
        profiles.append(sorted(maximal))
    profiles.sort(key=len)
    best = 0
    visits = 0

    def extend(i, group):
        nonlocal best, visits
        visits += 1
        if visits > _MAX_STATES:
            raise LimitExceeded("common-answer search exceeded its state budget")
        if group.bit_count() <= best.bit_count():
            return
        if i == len(profiles):
            best = group
            return
        for mask in profiles[i]:
            extend(i + 1, group & mask)

    extend(0, all_ids)
    return best


def _overlap_graph(orders, intervals, columns, all_ids):
    # Closed neighborhoods. A bit denotes a distinct numeric order.
    compatible = []
    for column in columns:
        compatible.append({
            v: sum(column[w] for w, (l, h) in intervals.items() if lo <= h and l <= hi)
            for v, (lo, hi) in intervals.items()
        })
    graph = []
    for order in orders:
        hits = all_ids
        for v, choices in zip(order, compatible):
            hits &= choices[v]
        graph.append(hits)
    return graph


def _component(graph, start):
    pending = 1 << start
    seen = 0
    while pending:
        bit = pending & -pending
        seen |= bit
        pending = (pending | graph[bit.bit_length() - 1]) & ~seen
    return seen


def _independent(graph, component, origin, max_shared):
    """Exact independent set in one component, anchored at the original order."""
    available = component & ~graph[origin]
    greedy = 1 << origin
    remaining = available
    while remaining:
        v = min(_members(remaining), key=lambda i: (graph[i] & remaining).bit_count())
        greedy |= 1 << v
        remaining &= ~graph[v]
    # The automorphisms that preserve this component act transitively on it.
    # Average the intersection with a random translate of a maximum clique.
    if greedy.bit_count() == component.bit_count() // max_shared:
        return greedy

    # Identical closed neighborhoods can contribute at most one vertex.
    # Keeping one representative preserves every attainable cardinality.
    representatives = {graph[i] & available: i for i in _members(available)}
    reduced = sum(1 << i for i in representatives.values())
    upper = component.bit_count() // max_shared
    if min(reduced.bit_count(), upper) > 180:
        raise LimitExceeded("separation search may exceed 180 levels")

    incumbent = greedy
    visits = 0

    def extend(mask, selection):
        nonlocal incumbent, visits
        visits += 1
        if visits > _MAX_STATES:
            raise LimitExceeded("separation search exceeded its state budget")
        if selection.bit_count() > incumbent.bit_count():
            incumbent = selection
        # Group the remaining orders into cliques. Any independent set
        # meets each at most once. This bound holds for every prefix too.
        ordered = []
        pool = mask
        bound = selection.bit_count()
        while pool:
            bound += 1
            compatible = pool
            while compatible:
                bit = compatible & -compatible
                v = bit.bit_length() - 1
                ordered.append((v, bound))
                pool ^= bit
                compatible &= pool & graph[v]
        for v, bound in reversed(ordered):
            if incumbent.bit_count() >= min(bound, upper):
                return
            extend(mask & ~graph[v], selection | (1 << v))
            mask ^= 1 << v

    extend(reduced, 1 << origin)
    return incumbent


def _packing(orders, original, graph, common_size, all_ids):
    # Move a certified optimum to each other component by reindexing positions.
    index = {row: i for i, row in enumerate(orders)}
    origin = index[original]
    group = _component(graph, origin)
    first = _independent(graph, group, origin, common_size)
    chosen = first
    remaining = all_ids ^ group
    while remaining:
        target = next(_members(remaining))
        positions = {v: [] for v in original}
        for i, v in enumerate(original):
            positions[v].append(i)
        perm = [positions[v].pop() for v in orders[target]]
        for i in _members(first):
            chosen |= 1 << index[tuple(orders[i][j] for j in perm)]
        remaining &= ~_component(graph, target)
    return chosen


def analyze(payload: dict) -> dict:
    """Return exact sizes and witnesses. See docs/scoring.md for scope and limits."""
    original, intervals, places = _inputs(payload)
    orders = _orders(original)
    all_ids = (1 << len(orders)) - 1
    columns = [{v: 0 for v in intervals} for _ in original]
    for i, row in enumerate(orders):
        for column, v in zip(columns, row):
            column[v] |= 1 << i
    common = _largest_common(original, intervals, columns, all_ids)
    answer = []
    for column in columns:
        active = [intervals[v] for v, mask in column.items() if common & mask]
        lo = max(l for l, h in active)
        hi = min(h for l, h in active)
        answer.append(_format(5 * (lo + hi), places + 1))
    graph = _overlap_graph(orders, intervals, columns, all_ids)
    chosen = _packing(orders, original, graph, common.bit_count(), all_ids)
    labels = {v: _format(v, places) for v in intervals}
    return {
        "order_count": len(orders),
        "orders": [[labels[v] for v in row] for row in orders],
        "original_order_id": orders.index(original),
        "overlap_pairs": sum(row.bit_count() - 1 for row in graph) // 2,
        "max_shared": common.bit_count(),
        "shared_answer": answer,
        "shared_order_ids": list(_members(common)),
        "max_separated": chosen.bit_count(),
        "separated_order_ids": list(_members(chosen)),
    }
