"""Synthetic checks for audit_reordered_predictions. No task files required."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_reordered_predictions as audit


def record(order, labels):
    return {"order": list(order), "predictions": list(labels)}


def example():
    return {
        "wave_a": [record("ab", "xy"), record("ba", "xy")],
        "wave_b": [record("ba", "xy"), record("ab", "xy")],
    }


class ReorderTest(unittest.TestCase):
    def test_fixed_slots(self):
        result = audit.audit(example())
        self.assertEqual(result["same_order"], {"differences": 0, "comparisons": 4})
        self.assertEqual(result["different_order"], {"differences": 4, "comparisons": 4})
        self.assertEqual(result["excess_disagreement"], 1.0)
        self.assertEqual(result["permutation_tail"], {"at_least_observed": 1, "permutations": 2})

    def test_source_consistency_and_constant_can_both_give_zero(self):
        for second, first in [("yx", "xy"), ("xx", "xx")]:
            rows = [record("ab", first), record("ba", second)]
            result = audit.audit({"wave_a": rows, "wave_b": rows[::-1]})
            self.assertEqual(result["excess_disagreement"], 0)
            self.assertEqual(result["permutation_tail"]["at_least_observed"], 2)

    def test_negative_estimate(self):
        data = example()
        for row in data["wave_b"]:
            row["predictions"].reverse()
        self.assertEqual(audit.audit(data)["excess_disagreement"], -1)

    def test_different_wave_order_and_nontrivial_ties(self):
        a = [record("abc", "uvv"), record("bca", "vvu"), record("cab", "vvu")]
        b = [record("cab", "vvu"), record("abc", "uvv"), record("bca", "vvu")]
        result = audit.audit({"wave_a": a, "wave_b": b})
        self.assertEqual(result, audit.audit({"wave_a": b[::-1], "wave_b": a}))
        self.assertEqual(result["same_order"]["differences"], 0)
        self.assertEqual(result["different_order"]["differences"], 8)
        self.assertEqual(result["permutation_tail"], {"at_least_observed": 2, "permutations": 6})

    def test_large_design_includes_every_layout(self):
        a = [record(o, "xxxyy") for o in itertools.islice(itertools.permutations("abcde"), 36)]
        b = a[:-1] + [record(a[-1]["order"], "yyyxx")]
        result = audit.audit({"wave_a": a, "wave_b": b[::-1]})
        self.assertEqual(result["same_order"]["differences"], 5)
        self.assertEqual(result["different_order"]["comparisons"], 36 * 35 * 5)
        self.assertIsNone(result["permutation_tail"])
        self.assertEqual(result["exact_layout_limit"], 9)

    def test_missing_extra_or_duplicate_layout(self):
        for rows in ([], [record("ab", "xy")], [record("ab", "xy")] * 2,
                     [record("ab", "xy"), record("ac", "yx")],
                     [record("bc", "xy"), record("cb", "xy")]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                audit.audit({**example(), "wave_b": rows})
        with self.assertRaises(ValueError):
            audit.audit({**example(), "key": []})

    def test_malformed_sheet(self):
        for row in (None, record("aa", "xy"), record("ab", "x"),
                    record("ab", ["x", 1]), record("ab", ["x", ""]),
                    record("ab", ["x", " x"]), record("ab", ["x", "\ud800"]),
                    record("ab", ["x", "y\x00"]), record([False, "a"], "xy"),
                    dict(record("ab", "xy"), reward=1)):
            data = example()
            data["wave_b"][0] = row
            with self.subTest(row=row), self.assertRaises(ValueError):
                audit.audit(data)

    def cli(self, payload):
        return subprocess.run([sys.executable, "-BS", audit.__file__], input=payload,
                              capture_output=True, timeout=10)

    def test_output_is_aggregate_only(self):
        payload = json.dumps(example()).replace('"a"', '"private_id"').replace('"y"', '"private_label"')
        result = self.cli(payload.encode())
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stderr, b"")
        self.assertNotIn(b"private", result.stdout)
        self.assertEqual(json.loads(result.stdout), audit.audit(example()))

    def test_fail_closed_without_input_echo(self):
        payload = json.dumps(example())
        duplicate = payload.replace('"order":', '"order":["private"],"order":', 1)
        for raw in (duplicate.encode(), b"private", b"\xff", b"[" * 3000,
                    b" " * audit.MAX_BYTES + payload.encode()):
            result = self.cli(raw)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, b"")
            self.assertNotIn(b"private", result.stderr)
            self.assertNotIn(b"Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()
