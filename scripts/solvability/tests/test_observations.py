"""Contrast local optimization with exhaustive global observation tables."""

import json
import random
import unittest
from itertools import combinations, product
from unittest.mock import patch

from solvability import observations
from solvability.observations import LimitExceeded, analyze


def factor(names, rows):
    return {"positions": list(names), "worlds": rows}


def exhaustive(payload):
    # No reduction by factors, constraints, probe equivalences or DP.
    names = [p for f in payload["factors"] for p in f["positions"]]
    cols = {p: i for i, p in enumerate(names)}
    probes = payload.get("probes", {p: [p] for p in names})
    worlds = {
        tuple(json.dumps(v) for row in rows for v in row)
        for rows in product(*(f["worlds"] for f in payload["factors"]))
    }
    readings = {
        name: tuple(tuple(w[cols[p]] for p in fields) for w in worlds)
        for name, fields in probes.items()
    }
    plans = set()
    for k in range(len(probes) + 1):
        for choice in combinations(probes, k):
            n = len(set(zip(*(readings[key] for key in choice)))) if choice else 1
            if n == len(worlds):
                plans.add(frozenset(choice))
        if plans:
            break
    return plans, worlds, cols


class ObservationTests(unittest.TestCase):
    def check_exact(self, payload):
        plans, worlds, cols = exhaustive(payload)
        got = analyze(payload)
        self.assertEqual(len(worlds), got["world_count"])
        self.assertEqual(set(cols), set(got["projections"]))
        for name, i in cols.items():
            values = [json.dumps(x) for x in got["projections"][name]]
            self.assertCountEqual(values, {w[i] for w in worlds})
        self.assertCountEqual(got["ambiguous_positions"],
                              (p for p, v in got["projections"].items() if len(v) > 1))
        self.assertEqual(got["optimal_count"], len(plans))
        if plans:
            sample = got["witness"]
            self.assertIn(frozenset(sample), plans)
            self.assertEqual(got["min_probes"], len(sample))
            self.assertEqual(got["min_probes"], len(next(iter(plans))))
            self.assertCountEqual(got["mandatory"], set.intersection(*map(set, plans)))
            self.assertIsNone(got["collision"])
        else:
            self.assertIsNone(got["min_probes"])
            self.assertIsNone(got["witness"])
            self.assertEqual(got["mandatory"], [])
            cert = got["collision"]
            f = payload["factors"][cert["factor"]]
            rows = [json.dumps(row) for row in f["worlds"]]
            for key in ["left", "right"]:
                self.assertIn(json.dumps(cert[key]), rows)
            self.assertNotEqual(json.dumps(cert["left"]), json.dumps(cert["right"]))
            visible = {p for group in payload["probes"].values() for p in group}
            for i, name in enumerate(f["positions"]):
                if name in visible:
                    self.assertEqual(json.dumps(cert["left"][i]), json.dumps(cert["right"][i]))

    def test_random_exhaustive(self):
        rng = random.Random(28)
        values = [None, False, 0, 1, True, "x"]
        for index in range(350):
            factors, names = [], []
            for f in range(rng.randrange(4)):
                positions = [f"{f}.{i}" for i in range(rng.randint(1, 3))]
                names.extend(positions)
                rows = [[rng.choice(values) for _ in positions]
                        for _ in range(rng.randint(1, 4))]
                factors.append(factor(positions, rows))
            payload = {"factors": factors}
            if index % 4:
                payload["probes"] = {
                    str(i): [x for x in names if rng.random() < 0.36]
                    for i in range(rng.randrange(9))
                }
            with self.subTest(index=index):
                self.check_exact(payload)

    def test_tied_group_choices(self):
        # Three optimum pairs, even though each hits the first edge twice or once.
        t = factor("abc", [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        self.check_exact({"factors": [t]})
        self.assertEqual(analyze({"factors": [t]})["optimal_count"], 3)
        # A dominated probe can still be part of a minimum set.
        self.check_exact({"factors": [factor("xyz", [[0, 0, 0], [1, 0, 0],
                                                        [0, 1, 0], [0, 1, 1]])],
                          "probes": {"a": ["x"], "b": ["x", "y"], "c": ["y", "z"]}})

    def test_shared_probe_and_empty_arrays(self):
        factors = [factor("a", [[0], [1]]), factor("b", [[0], [1]])]
        probes = {"either": ["a", "b"], "other": ["b", "a"], "dead": []}
        self.check_exact({"factors": factors, "probes": probes})
        self.check_exact({"factors": factors, "probes": {}})
        self.check_exact({"factors": []})
        self.check_exact({"factors": [factor("x", [[None], [None]])], "probes": {}})

    def test_scalar_identity_and_deduplication(self):
        f = factor(["Δ"], [[False], [0], ["0"], [None], [True], [1], [0]])
        self.check_exact({"factors": [f]})
        self.assertEqual(analyze({"factors": [f]})["world_count"], 6)

    def test_exact_large_product(self):
        factors = [factor([f"x{i}", f"y{i}"], [[0, 1], [1, 0]]) for i in range(600)]
        r = analyze({"factors": factors})
        self.assertEqual((r["world_count"], r["min_probes"], r["optimal_count"]),
                         (2 ** 600, 600, 2 ** 600))
        self.assertEqual(r["mandatory"], [])
        self.assertEqual(len(r["witness"]), 600)

    def test_reject_invalid_input(self):
        good = factor("a", [[1]])
        bad = [None, {}, {"factors": [], "extra": 1}, {"factors": None},
               {"factors": [good, good]}, {"factors": [{"positions": []}]}]
        for f in [factor([], [[]]), factor("aa", [[1, 2]]), factor([1], [[1]]),
                  factor([""], [[1]]), factor("a", []), factor("a", [[1, 2]]),
                  factor("a", [1]), *[factor("a", [[v]]) for v in [[], {}, 1.0, float("nan")]]]:
            bad.append({"factors": [f]})
        for p in [None, [], {"x": ["b"]}, {"x": ["a", "a"]}, {"x": "a"}, {"": []}]:
            bad.append({"factors": [good], "probes": p})
        for payload in bad:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                analyze(payload)

    def test_work_limits_raise_instead_of_false_infeasibility(self):
        for payload in [
            {"factors": [factor("a", [[0]] * 200_001)]},
            {"factors": [factor("a", [[i] for i in range(2001)])]},
            {"factors": [factor(["x" * 257], [[0]])]},
            {"factors": [factor("a", [[1 << 256]])]},
            {"factors": [factor("a", [["x" * 1025]])]},
            {"factors": [], "probes": {str(i): [] for i in range(4097)}},
        ]:
            with self.assertRaises(LimitExceeded):
                analyze(payload)
        tri = factor("abc", [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        for key in ("_MAX_STATES", "_MAX_VISITS", "_MAX_EDGES", "_MAX_INCIDENCES"):
            with self.subTest(key=key), patch.object(observations, key, 1):
                with self.assertRaises(LimitExceeded):
                    analyze({"factors": [tri]})


if __name__ == "__main__":
    unittest.main()
