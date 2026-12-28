"""Simulate the comparisons and independently minimize over all tiny plans."""

from fractions import Fraction
from itertools import combinations, permutations, product
import unittest

from solvability import thresholds


def direct(values, radii):
    ordered = sorted(set(values))
    positions = range(len(values))
    queries = list(product(positions, ordered[:-1]))
    widths = dict(zip(values, radii))
    rows = sorted(set(permutations(values)))
    for size in range(len(queries) + 1):
        for subset in combinations(queries, size):
            families = {}
            for row in rows:
                readings = tuple(row[i] <= t for i, t in subset)
                families.setdefault(readings, []).append(row)
            if all(max(x - widths[x] for x in col) <= min(x + widths[x] for x in col)
                   for group in families.values() for col in zip(*group)):
                return size


class ThresholdTests(unittest.TestCase):
    def test_cost_and_decoder(self):
        for values in [[4], [2, 2], [-1, 4], [0, 2, 4], [0, 2, 2, 5]]:
            for rr in product((0, 1, 3), repeat=len(set(values))):
                radius = dict(zip(sorted(set(values)), rr))
                radii = [radius[x] for x in values]
                plan = thresholds.analyze(dict(values=values, radii=radii))
                self.assertEqual(plan["pass_queries"], direct(values, radii))
                self.assertEqual(plan["exact_queries"], direct(values, [0] * len(values)))
                classes = set()
                for row in set(permutations(values)):
                    transcript = thresholds.read(plan, row)
                    classes.add(transcript)
                    ans = thresholds.predict(plan, transcript)
                    self.assertTrue(all(abs(value - Fraction(pred)) <= radius[value]
                                        for value, pred in zip(row, ans, strict=True)))
                self.assertEqual(len(classes), plan["transcripts"])

    def test_decimal_touch_and_precision(self):
        payload = {"values": ["-0.1", "0.3", "0.300000000000000000000000000001"],
                   "radii": ["0.2", "0.2", "0.2"]}
        plan = thresholds.analyze(payload)
        self.assertEqual(plan["thresholds_le"], ["0.3"])
        self.assertEqual(plan["pass_queries"], 2)
        self.assertEqual(thresholds.read(plan, payload["values"]), (0, 0))
        self.assertEqual(thresholds.predict(plan, (0, 0))[:2], ["0.1", "0.1"])

    def test_large_multiset_and_bad_transcript(self):
        plan = thresholds.analyze({"values": list(range(10)), "radii": [0] * 10})
        self.assertEqual(plan["transcripts"], 3628800)
        self.assertEqual(plan["pass_queries"], 81)
        for bad in [[], [0] * 9, [True] + list(range(1, 9)), [-1] * 9, [10] * 9]:
            with self.assertRaises(ValueError):
                thresholds.predict(plan, bad)
        with self.assertRaises(ValueError):
            thresholds.read(plan, [0])
