"""Cross-check the scoring API independently of its graph representation."""

from fractions import Fraction
from itertools import combinations, permutations
from random import Random
import unittest
from unittest.mock import patch

from solvability.scoring import LimitExceeded, analyze


class ScoringTests(unittest.TestCase):
    def verify(self, values, radii, expected=None):
        """Enumerate small families directly, without fixing the original order."""
        out = analyze({"values": values, "radii": radii})
        original = tuple(map(Fraction, values))
        radius = dict(zip(original, map(Fraction, radii)))
        orders = sorted(set(permutations(original)))
        self.assertEqual([tuple(map(Fraction, row)) for row in out["orders"]], orders)
        self.assertEqual(out["order_count"], len(orders))
        origin = out["original_order_id"]
        self.assertEqual(orders[origin], original)

        def overlap(a, b):
            return all(abs(x - y) <= radius[x] + radius[y] for x, y in zip(a, b))

        edges = {(i, j) for i, j in combinations(range(len(orders)), 2)
                 if overlap(orders[i], orders[j])}
        self.assertEqual(len(edges), out["overlap_pairs"])
        shared = out["shared_order_ids"]
        separated = out["separated_order_ids"]
        answer = tuple(map(Fraction, out["shared_answer"]))
        self.assertEqual(len(answer), len(values))
        hits = [i for i, row in enumerate(orders)
                if all(abs(x - a) <= radius[x] for x, a in zip(row, answer))]
        self.assertEqual(shared, hits)
        self.assertEqual(len(shared), out["max_shared"])
        self.assertIn(origin, shared)
        self.assertIn(origin, separated)
        self.assertEqual(sorted(set(separated)), separated)
        self.assertTrue(all(0 <= i < len(orders) for i in separated))
        self.assertEqual(len(separated), out["max_separated"])
        self.assertTrue(edges.isdisjoint(combinations(separated, 2)))
        if expected is not None:
            self.assertEqual((len(orders), len(edges), len(shared), len(separated)), expected)
            return
        # For small inputs, test every subset, independently checking all
        # coordinate intersections rather than extrapolating from graph edges.
        lower = {x: x - r for x, r in radius.items()}
        upper = {x: x + r for x, r in radius.items()}
        points = sorted(set(lower.values()) | set(upper.values()))
        ranks = {v: i for i, v in enumerate(points)}
        rows = [tuple((ranks[lower[x]], ranks[upper[x]]) for x in row) for row in orders]
        best_common = best_packing = 0
        for k in range(1, len(orders) + 1):
            for ids in combinations(range(len(orders)), k):
                if k > best_packing and edges.isdisjoint(combinations(ids, 2)):
                    best_packing = k
                if k > best_common:
                    cols = zip(*(rows[i] for i in ids))
                    if all(max(a for a, _ in col) <= min(b for _, b in col)
                           for col in cols):
                        best_common = k
        self.assertEqual((len(shared), len(separated)), (best_common, best_packing))

    def test_seeded_exhaustive_subsets(self):
        rng = Random(237)
        for n in (1, 2, 3, 4):
            for _ in range(30):
                x = [rng.randint(-3, 3) for _ in range(n)]
                if n == 4:
                    x[0] = x[-1]  # at most 4! / 2! = 12 unique orders
                r = {v: str(rng.randint(0, 7) / 2) for v in x}
                with self.subTest(values=x, radii=r):
                    self.verify(x, [r[v] for v in x])

    def test_contact_and_gap(self):
        self.verify(["0.1", "0.3"], ["0.1", "0.1"], (2, 1, 2, 1))
        self.verify(["0.1", "0.30000000000000000000000001"], ["0.1", "0.1"], (2, 0, 1, 2))
        self.verify([0, 1, 2], ["0.5"] * 3, (6, 6, 2, 3))
        self.verify(["-0.0", "+000", 0], [0, "0.0", "0"], (1, 0, 1, 1))
        long_row = analyze({"values": [1] * 9 + [2], "radii": [0] * 10})
        self.assertEqual(long_row["order_count"], 10)
        self.assertEqual(long_row["max_separated"], 10)

    def test_large_integer_and_exact_midpoint(self):
        huge = 10**63
        result = analyze({"values": [huge, huge + 1], "radii": [1, 1]})
        self.assertEqual(result["shared_answer"], [str(huge) + ".5"] * 2)
        result = analyze({"values": [-huge], "radii": [0]})
        self.assertEqual(analyze({"values": result["orders"][0], "radii": [0]}), result)
        self.verify(["-1.25", "-1.20"], ["0.1", "0.1"], (2, 1, 2, 1))

    def test_averaging_bound_can_be_loose(self):
        self.verify([0, 1, 2, 2, 4], [0, 0, 2, 2, 0], (60, 360, 4, 12))
        self.verify([0, 1, 2, 3, 4], [0, 0, 2, 3, 0], (120, 1500, 8, 12))

    def test_many_components(self):
        out = analyze({"values": [5, 2, 4, 0, 1, 3], "radii": ["0.5", 0, 0, 0, 0, 0]})
        self.assertEqual(out["max_separated"], 720)
        self.assertEqual(out["max_shared"], 1)
        out = analyze({"values": [5, 2, 4, 0, 1, 3], "radii": [1, 0, 0, 0, 0, 0]})
        self.assertEqual(out["max_separated"], 360)
        self.assertEqual(out["overlap_pairs"], 360)
        self.assertIn(out["original_order_id"], out["separated_order_ids"])

    def test_refused_cases(self):
        for payload in [None, {}, [], {"values": [1]}, {"values": [], "radii": []},
                        {"values": "1", "radii": [1]}, {"values": [1], "radii": [1, 2]},
                        {"values": [1], "radii": [0], "mae": 5},
                        {"values": [1] * 11, "radii": [0] * 11},
                        {"values": [0, "0.0"], "radii": [1, 0]},
                        {"values": [0], "radii": ["-0.00001"]}]:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                analyze(payload)
        for x in [None, [], {}, True, False, 0.5, float("inf"), float("nan"), "1e8",
                  "2/3", "", " 1", "\n", "１", ".", "1.", ".5", 10**64, "9" * 65]:
            with self.subTest(x=x), self.assertRaises(ValueError):
                analyze({"values": [x], "radii": [0]})
        with self.assertRaises(LimitExceeded):
            analyze({"values": list(range(7)), "radii": [0] * 7})
        with patch("solvability.scoring._MAX_STATES", 0), self.assertRaises(LimitExceeded):
            analyze({"values": [1, 2], "radii": [0, 0]})
        with patch("solvability.scoring._MAX_STATES", 16), self.assertRaisesRegex(
                LimitExceeded, "separation"):
            analyze({"values": [0, 1, 2, 2, 4], "radii": [0, 0, 2, 2, 0]})


if __name__ == "__main__":
    unittest.main()
