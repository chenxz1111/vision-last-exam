"""Independently certify support from archive coordinates by exact cover search."""
from pathlib import Path
import sys
import json
import numpy as np
from rebuild import recover

N = 854


def options(record):
    # Keep indices in archival order. Triple (i,i,i) is the original matching.
    a, b, c = ((record[:, :, 0]-1024)*np.pi/1024).T
    h, g, k = ((1024-record[:, :, 1])*6/2048).T
    ranks = []
    for layer, (s, r) in enumerate([(1, 0), (-1, 19), (1, 53)]):
        x, y = record[:, layer].T
        ranks.append(np.argsort(np.lexsort(((s*x+32*r) % 2048, y))) + 1)
    triples = {}
    for i in range(N):
        for j in np.flatnonzero(abs(k-h[i]) < .06):
            delta = c[j]-a[i]
            d = np.arctan2(np.sin(delta), np.cos(delta))/2
            if not .01 < abs(d) < 1.4:
                continue
            target = np.arcsinh(np.sinh((h[i]+k[j])/2)*d/np.sin(d))
            err = b-a[i]-d
            keep = (abs(g-target) < .03) & (np.cos(err) > np.cos(.03))
            for m in np.flatnonzero(keep):
                triple = (i, N+int(m), 2*N+int(j))
                triples[triple] = (ranks[0][i], ranks[1][m],
                                   ranks[2][j] * (1 if d < 0 else -1))
    return triples


def verify(triples, answer):
    # Bounds on recursion are conservative. An unfinished branch returns
    # unknown, so a timeout or depth cap can never count as a proof.
    edges = list(triples)
    active = [set() for _ in range(3*N)]
    for idx, row in enumerate(edges):
        for u in row:
            active[u].add(idx)
    baseline = {i for i, row in enumerate(edges) if len({j % N for j in row}) == 1}
    claimed = {i for i, row in enumerate(edges) if triples[row] in answer}
    assert len(baseline) == N and baseline <= claimed and len(claimed) == len(answer)
    hits = set(baseline)
    available = set(range(3*N))
    chosen = []
    adjacent = [set().union(*(active[u] for u in row)) for row in edges]

    def choose(idx, removed, todo):
        chosen.append(idx)
        available.difference_update(edges[idx])
        for j in adjacent[idx]:
            if j not in active[edges[j][0]]:
                continue
            removed.append(j)
            for v in edges[j]:
                active[v].remove(j)
                if v in available and len(active[v]) <= 1:
                    todo.append(v)

    def test(idx, depth, exposed):
        removed, todo = [], []
        offset = len(chosen)
        choose(idx, removed, todo)
        result = None
        while todo:
            v = todo.pop()
            if v in available:
                if not active[v]:
                    result = False
                    break
                choose(next(iter(active[v])), removed, todo)
        else:
            # Complete every untouched archive group by its diagonal edge.
            open_groups = {u % N for i in chosen[offset:] for u in edges[i]}
            gaps = (exposed | {u+t*N for u in open_groups for t in range(3)}) & available
            if not gaps:
                hits.update(chosen)
                result = True
            elif depth:
                v = min(gaps, key=lambda u: (len(active[u]), u))
                result = False
                for edge in sorted(active[v]):
                    value = test(edge, depth-1, gaps)
                    if value is True:
                        result = True
                        break
                    if value is None:
                        result = None
        for i in chosen[offset:]:
            available.update(edges[i])
        del chosen[offset:]
        for j in removed:
            for v in edges[j]:
                active[v].add(j)
        return result

    todo = [u for u in available if len(active[u]) == 1]
    while todo:
        u = todo.pop()
        if u in available:
            assert len(active[u]) == 1
            choose(next(iter(active[u])), [], todo)
    assert set(chosen) <= baseline
    remaining = set().union(*(active[u] for u in available))
    print('forced, remaining', len(chosen), len(remaining))
    for depth in [0, 1, 2, 5, 10, 20]:
        while True:
            before = len(remaining)
            for i in sorted(remaining-claimed):
                if test(i, depth, set()) is False:
                    remaining.remove(i)
                    for u in edges[i]:
                        active[u].remove(i)
            if len(remaining) == before:
                break
        print('depth, still unproved invalid', depth, len(remaining-claimed))
        if remaining <= claimed:
            break
    assert remaining <= claimed
    # A positive witness for every reported edge is also required.
    for i in sorted(claimed):
        if i not in hits:
            assert test(i, 60, set()) is True
    assert hits == claimed
    print('supported, excluded', len(hits), len(edges)-len(hits))


if __name__ == '__main__':
    record, _ = recover(Path(sys.argv[1]))
    key = json.loads((Path(__file__).resolve().parents[1]/'tests/gt.json').read_text())
    verify(options(record), set(map(tuple, key['triples'])))
