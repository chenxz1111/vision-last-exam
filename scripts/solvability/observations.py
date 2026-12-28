"""Exact, non-adaptive identification on a product of finite relations."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations


class LimitExceeded(ValueError):
    """The bounded exact algorithm refused this instance. No feasibility claim."""


_MAX_NAMES = 4096
_MAX_CELLS = 200_000
_MAX_PAIRS_WORK = 2_000_000
_MAX_EDGES = 8192
_MAX_INCIDENCES = 300_000
_MAX_STATES = 20_000
_MAX_VISITS = 300_000


def _bound(size: int, limit: int, what: str) -> None:
    if size > limit:
        raise LimitExceeded(f"{what} exceeds {limit}")


def _name(value):
    if type(value) is not str or not value:
        raise ValueError("expected a nonempty string name")
    _bound(len(value), 256, "name length")
    return value


def _atom(value):
    # True and 1 are different observations even though Python equates them.
    if type(value) is str:
        _bound(len(value), 1024, "value length")
    elif type(value) is int:
        _bound(value.bit_length(), 256, "integer bit length")
    elif value is not None and type(value) is not bool:
        raise ValueError("world values must be null, booleans, integers or strings")
    return type(value), value


def _relations(payload):
    if type(payload) is not dict or set(payload) - {"factors", "probes"}:
        raise ValueError("expected factors and optionally probes")
    factors = payload.get("factors")
    if type(factors) is not list:
        raise ValueError("factors must be an array")
    _bound(len(factors), _MAX_NAMES, "factor count")
    relations, projections = [], {}
    size, cells = 1, 0
    for factor in factors:
        if type(factor) is not dict or factor.keys() != {"positions", "worlds"}:
            raise ValueError("each factor needs exactly positions and worlds")
        names, worlds = factor["positions"], factor["worlds"]
        if type(names) is not list or not names or type(worlds) is not list or not worlds:
            raise ValueError("positions and worlds must be nonempty arrays")
        _bound(len(names) + len(projections), _MAX_NAMES, "position count")
        cells += len(names) * len(worlds)
        _bound(cells, _MAX_CELLS, "input cells")
        for name in names:
            if _name(name) in projections:
                raise ValueError("positions must be globally unique")
            projections[name] = []
        unique = {}
        for row in worlds:
            if type(row) is not list or len(row) != len(names):
                raise ValueError("world must be an array matching positions")
            unique[tuple(map(_atom, row))] = None
        rows = list(unique)
        size *= len(rows)
        _bound(size.bit_length(), 13_000, "world count bit length")
        for i, name in enumerate(names):
            projections[name] = [v for _, v in dict.fromkeys(r[i] for r in rows)]
        relations.append((names, rows))
    return relations, projections, size


def _index(payload, positions):
    probes = payload.get("probes", {x: [x] for x in positions})
    if type(probes) is not dict:
        raise ValueError("probes must map names to arrays of positions")
    _bound(len(probes), _MAX_NAMES, "probe count")
    names = sorted(map(_name, probes))
    readers = dict.fromkeys(positions, 0)
    memberships = 0
    for i, name in enumerate(names):
        fields = probes[name]
        if type(fields) is not list:
            raise ValueError("probe fields must be an array")
        memberships += len(fields)
        _bound(memberships, _MAX_CELLS, "probe memberships")
        for field in fields:
            if _name(field) not in readers:
                raise ValueError("probe refers to an unknown position")
            if readers[field] & (1 << i):
                raise ValueError("probe fields must be distinct")
            readers[field] |= 1 << i
    return names, readers


def _differences(relations, readers):
    edges = set()
    work = incidences = 0
    for i, (names, rows) in enumerate(relations):
        work += len(names) * len(rows) * (len(rows) - 1) // 2
        _bound(work, _MAX_PAIRS_WORK, "pair comparisons")
        fields = [readers[x] for x in names]
        for left, right in combinations(rows, 2):
            edge = 0
            for a, b, bits in zip(left, right, fields):
                if a != b:
                    edge |= bits
            if not edge:
                return None, {
                    "factor": i,
                    "left": [v for _, v in left],
                    "right": [v for _, v in right],
                }
            if edge not in edges:
                edges.add(edge)
                incidences += edge.bit_count()
                _bound(len(edges), _MAX_EDGES, "distinct constraints")
                _bound(incidences, _MAX_INCIDENCES, "constraint incidences")
    return sorted(edges), None


def _bits(mask):
    while mask:
        bit = mask & -mask
        yield bit
        mask -= bit


def _components(edges):
    # Connected components of the constraint/probe incidence graph.
    where = defaultdict(int)
    for i, edge in enumerate(edges):
        for probe in _bits(edge):
            where[probe] |= 1 << i
    unseen = (1 << len(edges)) - 1
    while unseen:
        fringe = unseen & -unseen
        seen = probes = 0
        while fringe:
            seen |= fringe
            new = 0
            for bit in _bits(fringe):
                new |= edges[bit.bit_length() - 1]
            fringe = 0
            for probe in _bits(new & ~probes):
                fringe |= where[probe]
            fringe &= ~seen
            probes |= new
        unseen &= ~seen
        groups = defaultdict(int)
        for probe in _bits(probes):
            groups[where[probe]] |= probe
        yield seen, groups


# Each entry holds minimum cost, multiplicity, one witness and the intersection
# of every plan attaining this cost. All masks refer to global probe IDs.
def _relax(table, key, entry):
    old = table.get(key)
    if old is None or entry[0] < old[0]:
        table[key] = entry
        _bound(len(table), _MAX_STATES, "live states")
    elif entry[0] == old[0]:
        table[key] = old[0], old[1] + entry[1], old[2], old[3] & entry[3]


def _solve(edges):
    total, number, witness, mandatory, visits = 0, 1, 0, 0, 0
    for target, groups in _components(edges):
        # Equal-coverage probes can replace each other. A minimum set cannot
        # include two of them. Keep their multiplicity and distinct names.
        choices = sorted(groups, key=lambda x: (-x.bit_count(), x))
        suffix = [0] * (len(choices) + 1)
        for i in reversed(range(len(choices))):
            suffix[i] = suffix[i + 1] | choices[i]
        plans = {0: (0, 1, 0, 0)}
        for i, covered in enumerate(choices):
            members = groups[covered]
            copies = members.bit_count()
            one = members & -members
            forced = one if copies == 1 else 0
            visits += len(plans)
            _bound(visits, _MAX_VISITS, "cumulative state visits")
            next_plans = {}
            for mask, entry in plans.items():
                if mask | suffix[i + 1] == target:
                    _relax(next_plans, mask, entry)
                if covered & ~mask:
                    cost, count, sample, common = entry
                    _relax(next_plans, mask | covered, (
                        cost + 1, count * copies, sample | one, common | forced,
                    ))
            plans = next_plans
        cost, count, sample, common = plans[target]
        total += cost
        number *= count
        witness |= sample
        mandatory |= common
    return total, number, witness, mandatory


def analyze(payload: dict) -> dict:
    """Return exact projection and probe statistics. See docs/observations.md."""
    relations, projections, count = _relations(payload)
    names, readers = _index(payload, projections)
    edges, collision = _differences(relations, readers)
    answer = {
        "world_count": count,
        "projections": projections,
        "ambiguous_positions": [k for k, v in projections.items() if len(v) > 1],
        "collision": collision,
    }
    if collision is not None:
        return dict(answer, min_probes=None, optimal_count=0, witness=None, mandatory=[])

    def labels(mask):
        return [names[b.bit_length() - 1] for b in _bits(mask)]

    cost, ways, example, required = _solve(edges)
    return dict(answer, min_probes=cost, optimal_count=ways,
                witness=labels(example), mandatory=labels(required))
